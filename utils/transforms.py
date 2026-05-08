import numpy as np

def look_at_rotation(p, target, up=np.array([0, 0, 1])):
    """
    Body-to-world rotation where body X points toward target.

    Convention matches euler_to_R: body X = forward, body Z = up-ish, body Y = Z x X.
    At euler=(0,0,0) and target along +X, result is the identity.
    """
    bx = target - p
    bx = bx / np.linalg.norm(bx)
    # Gram-Schmidt: remove forward component from up to get orthogonal body-Z
    bz = up - np.dot(up, bx) * bx
    bz = bz / np.linalg.norm(bz)
    by = np.cross(bz, bx)  # right-hand: Y = Z x X
    return np.stack([bx, by, bz], axis=1)  # columns: body X, Y, Z in world

# rotaion conversion
def rot_x(angle_rad):
    c,s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[1, 0, 0],
                     [0, c, -s],
                     [0, s, c]])

def rot_y(angle_rad):
    c,s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, 0, s],
                     [0, 1, 0],
                     [-s, 0, c]])

def rot_z(angle_rad):
    c,s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, -s, 0],
                     [s, c, 0],
                     [0, 0, 1]])

def euler_to_R(euler_deg):
    """Convert Euler angles (in degrees) to rotation matrix."""
    
    rx, ry, rz = np.deg2rad(euler_deg)
    return rot_z(rz) @ rot_y(ry) @ rot_x(rx)
