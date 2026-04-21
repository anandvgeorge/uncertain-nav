import numpy as np
import matplotlib.pyplot as plt


def render_landmarks(points, color="blue", size=5, show=True):
    """
    Minimal 3D visualization for landmarks.
    Designed to extend later (trajectory, rays, etc.)
    """

    points = np.asarray(points)
    assert points.shape[1] == 3, "Expected Nx3 points"

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    # Scatter plot
    ax.scatter(points[:, 0], points[:, 1], points[:, 2],
               c=color, s=size)

    # Axis labels
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    # Equal aspect ratio (important for geometry perception)
    set_equal_axes(ax, points)

    # Interactive rotation is enabled by default in matplotlib
    # (click + drag)

    if show:
        plt.show()

    return fig, ax


def set_equal_axes(ax, points):
    """
    Ensures equal scaling across axes so geometry is not distorted.
    """

    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]

    max_range = np.array([
        x.max() - x.min(),
        y.max() - y.min(),
        z.max() - z.min()
    ]).max() / 2.0

    mid_x = (x.max() + x.min()) * 0.5
    mid_y = (y.max() + y.min()) * 0.5
    mid_z = (z.max() + z.min()) * 0.5

    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    