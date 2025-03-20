import imwip
from imwip import diff
import numpy as np
from pylops import LinearOperator, VStack, Identity


def motionoperator(motion_geometry):
    """
    Create a motion operator for the given MotionGeometry.

    Parameters
    ----------
    motion_geometry : MotionGeometry
        The motion geometry defining the transformations for each frame.

    Returns
    -------
    MotionOperator
    """
    return MotionOperator(motion_geometry)

class MotionOperator(LinearOperator):
    """
    A motion operator that applies transformations based on the given MotionGeometry.
    """
    def __init__(self, motion_geometry):
        """
        Initialize the MotionOperator.

        Parameters
        ----------
        motion_geometry : MotionGeometry
            The motion geometry defining the transformations for multiple dynamic states.
        """
        self.motion_geometry = motion_geometry
        self.dtype = np.float32
        self.shape = self._get_operator_shape()
        self.imwip_learnable_params = self._create_imwip_learnable_params()
        self._transpose = MotionBackprojectionOperator(self)
        super().__init__(dtype=self.dtype, shape=self.shape)

    def _get_operator_shape(self):
        num_voxels_per_state = np.prod(self.motion_geometry.im_shape)
        num_voxels = np.prod(self.motion_geometry.im_shape) * self.motion_geometry.num_cycles * self.motion_geometry.num_dynamic_states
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
        Construct a motion operator for a single state based on the motion parameters.

        Parameters
        ----------
        state_id : int
            The ID of the state for which to create the operator.

        Returns
        -------
        pylops.LinearOperator
            The motion operator for the dynamic state.
        """
        state_params = self.motion_geometry.motion_parameters_dict[state_id]
        if state_id == 0:
            imwip_operator = Identity(int(np.prod(self.motion_geometry.im_shape)), dtype=np.float32)
        else:
            if self.motion_geometry.motion_type == "affine":
                from imwip import AffineWarpingOperator2D
                imwip_operator = AffineWarpingOperator2D(
                    im_shape=self.motion_geometry.im_shape,
                    A=state_params.get("A", None),
                    b=state_params.get("b", None),
                    scale=state_params.get("scale", None),
                    rotation=state_params.get("rotation", None),
                    translation=state_params.get("translation", None),
                    centered=state_params.get("centered", True),
                    degree=state_params.get("degree", 3),
                    adjoint_type=state_params.get("adjoint_type", "exact"),
                    derivative_type=state_params.get("derivative_type", "exact"),
                    indexing=state_params.get("indexing", "ij"),
                    backend=state_params.get("backend", None)
                )
            elif self.motion_geometry.motion_type == "deformation":
                from imwip import WarpingOperator2D
                imwip_operator = WarpingOperator2D(
                    u=state_params.get("u"),
                    v=state_params.get("v"),
                    ui=state_params.get("ui", None),
                    vi=state_params.get("vi", None),
                    degree=state_params.get("degree", 3),
                    adjoint_type=state_params.get("adjoint_type", "exact"),
                    backend=state_params.get("backend", None)
                )
            else:
                raise ValueError(f"Unsupported motion type: {self.motion_geometry.motion_type}")
        return imwip_operator

    def _create_pylops_time_series_operator(self):
        """Construct a Motion operator for all time steps."""
        operators = []
        for state_id in range(self.motion_geometry.num_dynamic_states):
            imwip_operator = self._create_imwip_warping_operator(state_id)
            operators.append(imwip_operator)

        motion_operator = VStack(operators)
        if self.motion_geometry.is_periodic:
            motion_operator = VStack([motion_operator] * self.motion_geometry.num_cycles)
        return motion_operator

    def _fp(self, volume):
        """Forward warping (static volume to movie)."""
        motion_operator = self._create_pylops_time_series_operator()
        movie = np.clip(motion_operator @ volume.ravel(), 0, 1)
        return movie

    def _bp(self, movie):
        """Backward warping (movie to static volume)."""
        motion_operator = self._create_pylops_time_series_operator()
        return motion_operator.H @ movie

    def _matvec(self, volume):
        """Forward operation (forward warping)."""
        return self._fp(volume) 
    
    def _rmatvec(self, movie):      
        """Adjoint operation (backward warping)."""
        return self._bp(movie)
    
    def _diff(self, volume, to=None):
        diff(self._create_pylops_time_series_operator(), volume, to=to)

    def __call__(self, volume):
        """
        Apply the block motion operator to a reference volume with additional parameters.

        Parameters
        ----------
        volume : np.ndarray
            The input reference volume to transform.
        kwargs : dict
            Additional parameters for the motion operator.

        Returns
        -------
        np.ndarray
            The time series of the transformed volumes.
        """
        return self._fp(volume)

    def transpose(self):
        """Return the adjoint (backprojection) operator."""
        return self._transpose

    def __getitem__(self, timestep):
        """Get the imwip operator for a specific time step."""
        operator = self._create_imwip_warping_operator(timestep)
        return operator

    @property
    def T(self):
        """The transpose operator."""
        return self.transpose()


class MotionBackprojectionOperator(LinearOperator):
    """
    Adjoint operator (backprojection) for motion operations.
    """

    def __init__(self, parent):
        self.parent = parent
        self.dtype = parent.dtype
        self.shape = (parent.shape[1], parent.shape[0])
        super().__init__(dtype=self.dtype, shape=self.shape)

    def _fp(self, volume):
        raise NotImplementedError("Forward projection not implemented for adjoint operator.")

    def _bp(self, movie):
        """Backward warping implementation."""
        return self.parent._bp(movie)

    def __call__(self, movie):
        return self._bp(movie)

    def transpose(self):
        """Return the forward motion operator."""
        return self.parent

    def _matvec(self, movie):
        """Forward operation (backprojection)."""
        return self._bp(movie)

    def _rmatvec(self, volume):
        """Adjoint operation (forward motion for adjoint)."""
        return self.parent._fp(volume)

    @property
    def T(self):
        """The transpose of the backprojection operator."""
        return self.transpose()