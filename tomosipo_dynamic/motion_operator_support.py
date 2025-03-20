import numpy as np
from pylops import LinearOperator, VStack, Identity

def create_motion_operator(motion_geometry, motion_backend="imwip", custom_operator=None):
    """
    Function to create a motion operator based on the chosen backend.

    Parameters
    ----------
    motion_geometry : MotionGeometry
        The motion geometry describing transformations.
    motion_backend : str, optional
        The motion backend to use ("imwip" or "custom"). Default is "imwip".
    custom_operator : callable, optional
        A user-defined function or class that returns a motion operator.

    Returns
    -------
    LinearOperator
        A motion operator based on the selected backend.
    """
    if motion_backend == "imwip":
        try:
            import imwip
        except ImportError:
            raise ImportError("imwip package is required for motion_backend='imwip'. Install it via `pip install imwip`.")

        return IMWIPMotionOperator(motion_geometry)
    
    elif motion_backend == "custom" and custom_operator is not None:
        return custom_operator(motion_geometry)
    
    else:
        raise ValueError(f"Unsupported motion backend: {motion_backend}. Choose 'imwip' or provide a 'custom_operator'.")

def apply_motion_operator(motion_operator, image):
    """
    Apply the motion operator to an image and return the transformed movie.

    Parameters
    ----------
    motion_operator : LinearOperator
        The motion operator to be applied.
    image : np.ndarray
        The input image to be transformed.

    Returns
    -------
    np.ndarray
        The transformed movie.
    """
    return motion_operator @ image.ravel()

class IMWIPMotionOperator(LinearOperator):
    """
    Motion operator using imwip's warping functionalities.
    """
    def __init__(self, motion_geometry):
        import imwip
        from imwip import AffineWarpingOperator2D, WarpingOperator2D
        self.motion_geometry = motion_geometry
        self.dtype = np.float32
        self.shape = self._get_operator_shape()
        self.imwip_learnable_params = self._create_imwip_learnable_params()
        self._transpose = IMWIPMotionBackprojectionOperator(self)
        self.AffineWarpingOperator2D = AffineWarpingOperator2D
        self.WarpingOperator2D = WarpingOperator2D
        super().__init__(dtype=self.dtype, shape=self.shape)

    def _get_operator_shape(self):
        num_voxels_per_state = np.prod(self.motion_geometry.im_shape)
        num_voxels = num_voxels_per_state * self.motion_geometry.num_cycles * self.motion_geometry.num_dynamic_states
        return (num_voxels, num_voxels_per_state)

    def _create_imwip_learnable_params(self):   
        learnable_params = set()
        motion_parameters_dict = self.motion_geometry.motion_parameters_dict
        for state_id in motion_parameters_dict:
            for key, value in motion_parameters_dict[state_id].items():
                learnable_params.add((key, np.shape(value), np.array(value).dtype))
        return list(learnable_params)

    def _create_imwip_warping_operator(self, state_id):
        """
        Create an imwip-based warping operator for a given state.
        """
        state_params = self.motion_geometry.motion_parameters_dict[state_id]
        if state_id == 0:
            return Identity(int(np.prod(self.motion_geometry.im_shape)), dtype=np.float32)
        
        if self.motion_geometry.motion_type == "affine":
            return self.AffineWarpingOperator2D(
                im_shape=self.motion_geometry.im_shape,
                **state_params
            )
        elif self.motion_geometry.motion_type == "deformation":
            return self.WarpingOperator2D(
                **state_params
            )
        else:
            raise ValueError(f"Unsupported motion type: {self.motion_geometry.motion_type}")

    def _create_pylops_time_series_operator(self):
        """Stack motion operators for all dynamic states."""
        operators = [self._create_imwip_warping_operator(state_id) for state_id in range(self.motion_geometry.num_dynamic_states)]
        motion_operator = VStack(operators)
        if self.motion_geometry.is_periodic:
            motion_operator = VStack([motion_operator] * self.motion_geometry.num_cycles)
        return motion_operator

    def _matvec(self, volume):
        return np.clip(self._create_pylops_time_series_operator() @ volume.ravel(), 0, 1)

    def _rmatvec(self, movie):
        return self._create_pylops_time_series_operator().H @ movie

    def __call__(self, volume):
        return self._matvec(volume)

    def transpose(self):
        return self._transpose

    @property
    def T(self):
        return self.transpose()


class IMWIPMotionBackprojectionOperator(LinearOperator):
    """
    Adjoint operator for motion operations.
    """
    def __init__(self, parent):
        self.parent = parent
        self.dtype = parent.dtype
        self.shape = (parent.shape[1], parent.shape[0])
        super().__init__(dtype=self.dtype, shape=self.shape)

    def _matvec(self, movie):
        return self.parent._rmatvec(movie)

    def _rmatvec(self, volume):
        return self.parent._matvec(volume)

    def __call__(self, movie):
        return self._matvec(movie)

    def transpose(self):
        return self.parent

    @property
    def T(self):
        return self.transpose()
