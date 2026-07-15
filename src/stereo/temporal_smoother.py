"""Temporal smoothing for depth/disparity maps."""

import numpy as np
from ..utils.logger import get_logger

logger = get_logger(__name__)

try:
    import cupy as cp
    USE_CUPY = True
except ImportError:
    cp = np
    USE_CUPY = False


class TemporalSmootherCPU:
    """IIR filter for temporal depth smoothing on CPU."""
    
    def __init__(self, alpha: float = 0.3, motion_weight: float = 0.5):
        """
        Initialize temporal smoother.
        
        Parameters
        ----------
        alpha : float
            IIR filter coefficient (0-1), higher = more smoothing
        motion_weight : float
            Weight for motion-based alpha adaptation
        """
        self.alpha = alpha
        self.motion_weight = motion_weight
        self.prev_disp = None
        self.prev_image = None
    
    def smooth(self, disparity: np.ndarray, image: np.ndarray = None,
               motion_score: float = 0.0) -> np.ndarray:
        """
        Apply temporal smoothing to disparity map.
        
        Parameters
        ----------
        disparity : np.ndarray
            Current disparity map (H, W), float32
        image : np.ndarray
            Current grayscale image (H, W), uint8, optional
        motion_score : float
            Motion score (0-1), higher = faster motion
        
        Returns
        -------
        np.ndarray
            Smoothed disparity map (H, W), float32
        """
        if self.prev_disp is None:
            self.prev_disp = disparity.copy()
            if image is not None:
                self.prev_image = image.copy()
            return disparity
        
        # Motion-adaptive alpha: higher motion = lower alpha (less smoothing)
        adaptive_alpha = self.alpha * (1.0 - self.motion_weight * motion_score)
        adaptive_alpha = np.clip(adaptive_alpha, 0.0, 1.0)
        
        # IIR filter: smoothed = alpha * current + (1-alpha) * previous
        smoothed = adaptive_alpha * disparity + (1.0 - adaptive_alpha) * self.prev_disp
        
        # Update previous
        self.prev_disp = smoothed.copy()
        if image is not None:
            self.prev_image = image.copy()
        
        return smoothed


class TemporalSmootherGPU:
    """IIR filter for temporal depth smoothing on GPU."""
    
    def __init__(self, alpha: float = 0.3, motion_weight: float = 0.5,
                 buffer_manager=None):
        """
        Initialize temporal smoother.
        
        Parameters
        ----------
        alpha : float
            IIR filter coefficient (0-1), higher = more smoothing
        motion_weight : float
            Weight for motion-based alpha adaptation
        """
        self.alpha = alpha
        self.motion_weight = motion_weight
        self.buffer_manager = buffer_manager
        self.prev_disp = None
        self.prev_image = None
        self._initialized = False
        self._shape = None
        
        if not USE_CUPY:
            logger.warning("CuPy not available, will use CPU fallback")
            self.cpu_smoother = TemporalSmootherCPU(alpha, motion_weight)
    
    def smooth(self, disparity, image=None, motion_score: float = 0.0,
               out=None):
        """
        Apply temporal smoothing to disparity map.
        
        Parameters
        ----------
        disparity : np.ndarray
            Current disparity map on GPU (H, W), float32
        image : np.ndarray
            Current grayscale image on GPU (H, W), uint8, optional
        motion_score : float
            Motion score (0-1), higher = faster motion
        
        Returns
        -------
        np.ndarray
            Smoothed disparity map on GPU (H, W), float32
        """
        if not USE_CUPY:
            logger.warning("CuPy not available, falling back to CPU")
            return self.cpu_smoother.smooth(disparity, image, motion_score)
        
        if not isinstance(disparity, cp.ndarray):
            raise TypeError("TemporalSmootherGPU requires a GPU-owned disparity array")
        if image is not None and not isinstance(image, cp.ndarray):
            raise TypeError("TemporalSmootherGPU requires a GPU-owned guide image")

        if self._shape != disparity.shape:
            self._shape = disparity.shape
            self._initialized = False

        if self.buffer_manager is not None:
            previous = self.buffer_manager.temporal_previous_buffer
        else:
            if self.prev_disp is None or self.prev_disp.shape != disparity.shape:
                self.prev_disp = cp.empty_like(disparity)
                self._initialized = False
            previous = self.prev_disp

        if out is None:
            out = cp.empty_like(disparity)

        if not self._initialized:
            cp.copyto(previous, disparity)
            cp.copyto(out, disparity)
            self._initialized = True
            return out
        
        # Motion-adaptive alpha: higher motion = lower alpha (less smoothing)
        adaptive_alpha = self.alpha * (1.0 - self.motion_weight * motion_score)
        adaptive_alpha = max(0.0, min(1.0, adaptive_alpha))
        
        smooth_kernel = cp.RawKernel(r'''
        extern "C" __global__
        void temporal_smooth_kernel(
            const float* __restrict__ current,
            const float* __restrict__ previous,
            float* __restrict__ output,
            const int size,
            const float alpha
        ) {
            const int index = blockIdx.x * blockDim.x + threadIdx.x;
            if (index >= size) return;
            output[index] = alpha * current[index] + (1.0f - alpha) * previous[index];
        }
        ''', 'temporal_smooth_kernel')

        size = disparity.size
        threads = 256
        blocks = (size + threads - 1) // threads
        smooth_kernel((blocks,), (threads,), (disparity, previous, out, size, adaptive_alpha))
        cp.copyto(previous, out)
        return out
