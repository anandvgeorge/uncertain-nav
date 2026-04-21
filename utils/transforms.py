import numpy as np

def look_at_rotation(p, target, up=np.array([0, 0, 1])):
    z = target - p
    z = z / np.linalg.norm(z)

    x = np.cross(up, z)
    x = x / np.linalg.norm(x)

    y = np.cross(z, x)

    return np.stack([x, y, z], axis=1)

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
