"""Memory manager for VRAM/RAM budget tracking and eviction policies."""

from dataclasses import dataclass

import numpy as np

from ..utils.logger import get_logger

logger = get_logger(__name__)

try:
    import cupy as cp
    CUPY_AVAILABLE = True
except ImportError:
    cp = None
    CUPY_AVAILABLE = False

try:
    import torch
    TORCH_CUDA_AVAILABLE = torch.cuda.is_available()
except ImportError:
    TORCH_CUDA_AVAILABLE = False


@dataclass
class GPUFrame:
    """GPU-owned stereo frame buffers."""

    left: object
    right: object
    disparity: object
    depth: object
    normals: object | None = None


class GPUBufferManager:
    """Owns persistent GPU buffers used by the frame processing pipeline."""

    def __init__(self, config: dict, array_module=None):
        if array_module is None:
            if not CUPY_AVAILABLE:
                raise RuntimeError("CuPy is required for GPUBufferManager")
            array_module = cp

        self.config = config
        self.xp = array_module
        self._buffers: dict[str, object] = {}
        self._pinned_arrays: dict[str, np.ndarray] = {}
        self._pinned_memory: dict[str, object] = {}
        self._allocation_count = 0
        self._frame: GPUFrame | None = None

    def _ensure_buffer(self, name: str, shape: tuple[int, ...], dtype):
        dtype = np.dtype(dtype)
        buffer = self._buffers.get(name)
        if buffer is None or buffer.shape != shape or buffer.dtype != dtype:
            buffer = self.xp.empty(shape, dtype=dtype)
            self._buffers[name] = buffer
            self._allocation_count += 1
        return buffer

    def _ensure_pinned_image(self, name: str, shape: tuple[int, int]) -> np.ndarray:
        array = self._pinned_arrays.get(name)
        if array is not None and array.shape == shape:
            return array

        memory = cp.cuda.alloc_pinned_memory(int(np.prod(shape)))
        array = np.frombuffer(memory, dtype=np.uint8, count=int(np.prod(shape))).reshape(shape)
        self._pinned_memory[name] = memory
        self._pinned_arrays[name] = array
        return array

    def _copy_image(self, target, source, pinned_name: str) -> None:
        if source.ndim != 2 or source.dtype != np.dtype(np.uint8):
            raise ValueError("Stereo images must be 2D uint8 arrays")
        if source.shape != target.shape:
            raise ValueError("Stereo image shape does not match allocated frame buffers")

        if CUPY_AVAILABLE and self.xp is cp:
            if isinstance(source, cp.ndarray):
                cp.copyto(target, source)
                return
            if self.config.get("gpu_use_pinned_input", True):
                pinned = self._ensure_pinned_image(pinned_name, source.shape)
                np.copyto(pinned, source)
                target.set(pinned)
                return
            target.set(source)
            return

        self.xp.copyto(target, source)

    def prepare_stereo_frame(self, left, right, max_disparity: int) -> GPUFrame:
        """Allocate once per resolution and upload the next stereo pair."""
        if left.shape != right.shape:
            raise ValueError("Left and right stereo images must have the same shape")
        if len(left.shape) != 2:
            raise ValueError("Stereo images must be grayscale")

        height, width = left.shape
        image_shape = (height, width)
        volume_shape = (height, width, int(max_disparity))

        left_buffer = self._ensure_buffer("left", image_shape, self.xp.uint8)
        right_buffer = self._ensure_buffer("right", image_shape, self.xp.uint8)
        self._ensure_buffer("left_census", image_shape, self.xp.uint64)
        self._ensure_buffer("right_census", image_shape, self.xp.uint64)
        self._ensure_buffer("cost_volume", volume_shape, self.xp.uint16)
        self._ensure_buffer("path_cost", volume_shape, self.xp.float32)
        self._ensure_buffer("integer_disparity", image_shape, self.xp.int32)
        disparity = self._ensure_buffer("disparity", image_shape, self.xp.float32)
        self._ensure_buffer("disparity_scratch", image_shape, self.xp.float32)
        self._ensure_buffer("validity", image_shape, self.xp.uint8)
        self._ensure_buffer("temporal_previous", image_shape, self.xp.float32)
        depth = self._ensure_buffer("depth", image_shape, self.xp.float32)

        self._copy_image(left_buffer, left, "left")
        self._copy_image(right_buffer, right, "right")

        if self._frame is None:
            self._frame = GPUFrame(left_buffer, right_buffer, disparity, depth)
        else:
            self._frame.left = left_buffer
            self._frame.right = right_buffer
            self._frame.disparity = disparity
            self._frame.depth = depth
        return self._frame

    def set_disparity(self, disparity) -> None:
        if self._frame is None:
            raise RuntimeError("No stereo frame has been prepared")
        self._frame.disparity = disparity

    @property
    def frame(self) -> GPUFrame:
        if self._frame is None:
            raise RuntimeError("No stereo frame has been prepared")
        return self._frame

    @property
    def left_buffer(self):
        return self._buffers["left"]

    @property
    def right_buffer(self):
        return self._buffers["right"]

    @property
    def left_census_buffer(self):
        return self._buffers["left_census"]

    @property
    def right_census_buffer(self):
        return self._buffers["right_census"]

    @property
    def cost_volume_buffer(self):
        return self._buffers["cost_volume"]

    @property
    def path_cost_buffer(self):
        return self._buffers["path_cost"]

    @property
    def integer_disparity_buffer(self):
        return self._buffers["integer_disparity"]

    @property
    def disparity_buffer(self):
        return self._buffers["disparity"]

    @property
    def disparity_scratch_buffer(self):
        return self._buffers["disparity_scratch"]

    @property
    def validity_buffer(self):
        return self._buffers["validity"]

    @property
    def temporal_previous_buffer(self):
        return self._buffers["temporal_previous"]

    @property
    def depth_buffer(self):
        return self._buffers["depth"]

    @property
    def allocation_count(self) -> int:
        return self._allocation_count

    def get_memory_info(self) -> dict[str, int]:
        info = {
            "managed_allocations": self._allocation_count,
            "managed_bytes": sum(buffer.nbytes for buffer in self._buffers.values()),
        }
        if CUPY_AVAILABLE and self.xp is cp:
            pool = cp.get_default_memory_pool()
            info["pool_used_bytes"] = pool.used_bytes()
            info["pool_total_bytes"] = pool.total_bytes()
        return info


class MemoryManager:
    """Manages VRAM/RAM budget tracking and eviction policies with CUDA stream support."""
    
    def __init__(self, config: dict, mode: str = 'cpu_only'):
        """
        Initialize memory manager.
        
        Parameters
        ----------
        config : dict
            Configuration dictionary
        mode : str
            Acceleration mode ('cpu_only', 'full_gpu', 'gpu_light')
        """
        self.config = config
        self.mode = mode
        
        # Memory limits
        if mode == 'full_gpu' and CUPY_AVAILABLE:
            self.vram_limit = config.get('gpu_memory_pool_limit', 2147483648)  # 2GB default
            self.pinned_limit = config.get('gpu_pinned_memory_limit', 536870912)  # 512MB default
            self._setup_gpu_memory_pool()
            
            # CUDA stream for async operations
            self.stream = cp.cuda.Stream()
            logger.info("CUDA stream created for async operations")
        else:
            self.vram_limit = None
            self.pinned_limit = None
            self.stream = None
        
        # RAM limit (for CPU mode)
        self.ram_limit = config.get('ram_limit', 8 * 1024**3)  # 8GB default
        
        logger.info(f"MemoryManager initialized: mode={mode}, vram_limit={self.vram_limit}, ram_limit={self.ram_limit}")
    
    def _setup_gpu_memory_pool(self):
        """Setup CuPy memory pool for GPU mode."""
        if not CUPY_AVAILABLE:
            return
        
        try:
            mempool = cp.get_default_memory_pool()
            mempool.set_limit(self.vram_limit)
            
            pinned_mempool = cp.get_default_pinned_memory_pool()
            pinned_mempool.set_limit(self.pinned_limit)
            
            logger.info(f"GPU memory pool configured: limit={self.vram_limit / (1024**3):.2f} GB")
        except Exception as e:
            logger.warning(f"Failed to configure GPU memory pool: {e}")
    
    def get_stream(self):
        """
        Get CUDA stream for async operations.
        
        Returns
        -------
        cp.cuda.Stream or None
            CUDA stream if available
        """
        return self.stream
    
    def synchronize_stream(self):
        """Synchronize CUDA stream if available."""
        if self.stream is not None:
            self.stream.synchronize()
    
    def get_vram_usage(self) -> float:
        """
        Get current VRAM usage in bytes.
        
        Returns
        -------
        float
            VRAM usage in bytes, 0 if unavailable
        """
        if TORCH_CUDA_AVAILABLE:
            try:
                return torch.cuda.memory_allocated()
            except Exception:
                pass
        if CUPY_AVAILABLE:
            try:
                mempool = cp.get_default_memory_pool()
                return mempool.used_bytes()
            except Exception:
                pass
        return 0.0
    
    def get_vram_free(self) -> float:
        """
        Get free VRAM in bytes.
        
        Returns
        -------
        float
            Free VRAM in bytes, 0 if unavailable
        """
        if TORCH_CUDA_AVAILABLE:
            try:
                return torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated()
            except Exception:
                pass
        return 0.0
    
    def check_vram_pressure(self, threshold: float = 0.9) -> bool:
        """
        Check if VRAM pressure is high.
        
        Parameters
        ----------
        threshold : float
            Pressure threshold (0-1)
        
        Returns
        -------
        bool
            True if VRAM pressure exceeds threshold
        """
        if self.vram_limit is None:
            return False
        
        usage = self.get_vram_usage()
        pressure = usage / self.vram_limit if self.vram_limit > 0 else 0.0
        return pressure > threshold
    
    def should_evict(self, current_usage: float, new_allocation: float) -> bool:
        """
        Determine if eviction is needed for new allocation.
        
        Parameters
        ----------
        current_usage : float
            Current memory usage in bytes
        new_allocation : float
            New allocation size in bytes
        
        Returns
        -------
        bool
            True if eviction should occur
        """
        if self.vram_limit is None:
            return False
        
        projected = current_usage + new_allocation
        return projected > self.vram_limit
    
    def free_all_gpu_memory(self):
        """Free all unused GPU memory."""
        if CUPY_AVAILABLE:
            try:
                mempool = cp.get_default_memory_pool()
                mempool.free_all_blocks()
                logger.info("Freed all unused GPU memory blocks")
            except Exception as e:
                logger.warning(f"Failed to free GPU memory: {e}")
        
        if TORCH_CUDA_AVAILABLE:
            try:
                torch.cuda.empty_cache()
                logger.info("Cleared PyTorch CUDA cache")
            except Exception as e:
                logger.warning(f"Failed to clear CUDA cache: {e}")
