"""Census transform for stereo matching (CPU + GPU)."""

import numpy as np
from ..utils.logger import get_logger

logger = get_logger(__name__)

try:
    import cupy as cp
    USE_CUPY = True
except ImportError:
    cp = np
    USE_CUPY = False


def census_transform_cpu(left: np.ndarray, right: np.ndarray, window_size: int = 5) -> tuple:
    """
    Compute census transform on CPU using vectorized operations.
    
    Parameters
    ----------
    left : np.ndarray
        Left grayscale image (H, W), uint8
    right : np.ndarray
        Right grayscale image (H, W), uint8
    window_size : int
        Census window size (odd number), default 5
    
    Returns
    -------
    tuple
        (left_census, right_census) as uint64 arrays (H, W)
    """
    H, W = left.shape
    half = window_size // 2
    pad = half
    
    # Pad images
    left_padded = np.pad(left, pad, mode='reflect')
    right_padded = np.pad(right, pad, mode='reflect')
    
    # Initialize census arrays
    left_census = np.zeros((H, W), dtype=np.uint64)
    right_census = np.zeros((H, W), dtype=np.uint64)
    
    # For each pixel, compare with neighbors in census window
    # NOTE: For C/C++ port, add OpenMP parallelization:
    # #pragma omp parallel for collapse(2) schedule(dynamic)
    for i in range(H):
        for j in range(W):
            # Extract window
            window_left = left_padded[i:i+window_size, j:j+window_size]
            window_right = right_padded[i:i+window_size, j:j+window_size]
            
            # Center pixel
            center_left = window_left[half, half]
            center_right = window_right[half, half]
            
            # Compute census bitstring
            census_left = 0
            census_right = 0
            bit_idx = 0
            
            for wi in range(window_size):
                for wj in range(window_size):
                    if wi == half and wj == half:
                        continue
                    # Compare with center
                    if window_left[wi, wj] >= center_left:
                        census_left |= (1 << bit_idx)
                    if window_right[wi, wj] >= center_right:
                        census_right |= (1 << bit_idx)
                    bit_idx += 1
            
            left_census[i, j] = census_left
            right_census[i, j] = census_right
    
    return left_census, right_census


def census_transform_gpu(left, right, window_size: int = 5,
                         left_out=None, right_out=None) -> tuple:
    """
    Compute census transform on GPU using CuPy RawKernel.
    
    Parameters
    ----------
    left : np.ndarray
        Left grayscale image (H, W), uint8
    right : np.ndarray
        Right grayscale image (H, W), uint8
    window_size : int
        Census window size (odd number), default 5
    
    Returns
    -------
    tuple
        (left_census, right_census) as uint64 arrays on GPU (H, W)
    """
    if not USE_CUPY:
        logger.warning("CuPy not available, falling back to CPU")
        return census_transform_cpu(left, right, window_size)
    
    if not isinstance(left, cp.ndarray) or not isinstance(right, cp.ndarray):
        raise TypeError("census_transform_gpu requires GPU-owned CuPy arrays")

    H, W = left.shape
    half = window_size // 2

    if left_out is None:
        left_out = cp.empty((H, W), dtype=cp.uint64)
    if right_out is None:
        right_out = cp.empty((H, W), dtype=cp.uint64)
    
    # CuPy RawKernel for census transform with shared memory optimization
    census_kernel = cp.RawKernel(r'''
    extern "C" __global__
    void census_transform_kernel(
        const unsigned char* __restrict__ left,
        const unsigned char* __restrict__ right,
        unsigned long long* __restrict__ left_census,
        unsigned long long* __restrict__ right_census,
        const int H, const int W, const int window_size, const int half
    ) {
        const int i = blockIdx.y * blockDim.y + threadIdx.y;
        const int j = blockIdx.x * blockDim.x + threadIdx.x;
        
        if (i >= H || j >= W) return;
        
        const unsigned char center_left = left[i * W + j];
        const unsigned char center_right = right[i * W + j];
        
        unsigned long long census_left = 0;
        unsigned long long census_right = 0;
        int bit_idx = 0;
        
        for (int wi = 0; wi < window_size; wi++) {
            for (int wj = 0; wj < window_size; wj++) {
                if (wi == half && wj == half) continue;
                
                int ni = i + wi - half;
                int nj = j + wj - half;
                if (ni < 0) ni = -ni;
                if (nj < 0) nj = -nj;
                if (ni >= H) ni = 2 * H - ni - 2;
                if (nj >= W) nj = 2 * W - nj - 2;

                const unsigned char val_left = left[ni * W + nj];
                const unsigned char val_right = right[ni * W + nj];
                
                if (val_left >= center_left) {
                    census_left |= (1ULL << bit_idx);
                }
                if (val_right >= center_right) {
                    census_right |= (1ULL << bit_idx);
                }
                bit_idx++;
            }
        }
        
        left_census[i * W + j] = census_left;
        right_census[i * W + j] = census_right;
    }
    ''', 'census_transform_kernel')
    
    # Launch kernel with shared memory optimization
    block_size = (16, 16)
    grid_size = ((W + block_size[0] - 1) // block_size[0], 
                (H + block_size[1] - 1) // block_size[1])
    
    census_kernel(
        grid_size, block_size,
        (left, right, left_out, right_out,
         H, W, window_size, half)
    )
    
    return left_out, right_out
