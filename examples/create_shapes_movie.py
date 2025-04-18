import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Polygon
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
import imageio
from IPython.display import Image, display

image_size = 128
num_frames = 64
circle_speed = 1.5
triangle_speed = 0.5

square_pos = (10, 10)
circle_start = (10, 110)
triangle_start = np.array([10, 70])

triangle_side = 20

def create_triangle(center):
    """Returns the 3 vertices of an equilateral triangle centered at a point."""
    h = np.sqrt(3) / 2 * triangle_side
    cx, cy = center
    return np.array([
        [cx, cy + 2 * h / 3],
        [cx - triangle_side / 2, cy - h / 3],
        [cx + triangle_side / 2, cy - h / 3]
    ])

frames = []

for frame in range(num_frames):
    fig, ax = plt.subplots(figsize=(1.28, 1.28), dpi=100)
    canvas = FigureCanvas(fig)
    
    ax.set_xlim(0, image_size)
    ax.set_ylim(0, image_size)
    ax.set_facecolor('black')
    fig.patch.set_facecolor('black')
    ax.axis('off')

    square = Rectangle(square_pos, 20, 20, color='white')
    ax.add_patch(square)

    circle_x = circle_start[0] + frame * circle_speed
    circle = Circle((circle_x, circle_start[1]), 10, color='white')
    ax.add_patch(circle)

    tri_center = triangle_start + frame * np.array([triangle_speed, -triangle_speed])
    triangle_points = create_triangle(tri_center)
    triangle = Polygon(triangle_points, closed=True, color='white')
    ax.add_patch(triangle)

    canvas.draw()
    image = np.frombuffer(canvas.tostring_rgb(), dtype='uint8')
    image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    frames.append(image)
    plt.close(fig)

gif_filename = "shapes.gif"
imageio.mimsave(gif_filename, frames, fps=15)
print(f"GIF saved as {gif_filename}")