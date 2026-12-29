import numpy as np
from MeshAndCollisions import MeshHelper


class Sprite:

  def __init__(
      self,
      vertices: np.ndarray,
      faces: np.ndarray,
      convex,
      mesh_id: int,
      bounding_box=None,
      scale=(1.0, 1.0, 1.0),
      position=(0.0, 0.0, 0.0),
      mass: float | None = None,
  ):
    self.vertices = vertices
    self.faces = faces
    self.convex = convex
    self.mesh_id = mesh_id
    self.bounding_box = bounding_box

    self.scale = np.asarray(scale, dtype=np.float32)
    self.position = np.asarray(position, dtype=np.float64)
    self.rot_mat = np.eye(3, dtype=np.float64)
    self.mass = (
        float(mass)
        if mass is not None
        else MeshHelper.get_volume(vertices, faces)
    )

  def step(self, dt: float):
    pass
