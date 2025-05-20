import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from skimage.data import shepp_logan_phantom
from skimage.transform import resize, rescale
import imageio

# Parameters
image_size = 128
num_frames = 64

# Base phantom image
base_image = resize(shepp_logan_phantom(), (image_size, image_size), anti_aliasing=True)

# Output frames list
frames = []

for frame in range(num_frames):
    # Compute scaling factor s_i
    s_i = 1 - 0.2 * np.sin(5 * 2 * np.pi * frame / 128)

    # Apply isotropic scaling
    scaled = rescale(base_image, scale=s_i, mode='reflect', channel_axis=None, anti_aliasing=True)
    scaled_size = scaled.shape[0]

    # Crop or pad to 128x128
    if scaled_size < image_size:
        pad_total = image_size - scaled_size
        pad_before = pad_total // 2
        pad_after = pad_total - pad_before
        frame_image = np.pad(scaled, ((pad_before, pad_after), (pad_before, pad_after)), mode='constant', constant_values=0)
        
    else:
        crop_start = (scaled_size - image_size) // 2
        frame_image = scaled[crop_start:crop_start + image_size, crop_start:crop_start + image_size]
    
    frame_image = frame_image[:image_size, :image_size] 

    if frame_image.shape != (128, 128):
        print(f"Warning: frame {frame} has shape {frame_image.shape}")

    
    # Plot the frame using matplotlib
    fig, ax = plt.subplots(figsize=(1.28, 1.28), dpi=100)
    canvas = FigureCanvas(fig)

    ax.imshow(frame_image, cmap='gray', vmin=0, vmax=1)
    ax.axis('off')
    fig.tight_layout(pad=0)

    canvas.draw()
    image = np.frombuffer(canvas.tostring_rgb(), dtype='uint8')
    image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    frames.append(image)
    plt.close(fig)

num_frames = len(frames)
print(f"num_frames: {num_frames}")

# Save to GIF
gif_filename = "breathing_phantom.gif"
imageio.mimsave(gif_filename, frames, fps=15)
print(f"GIF saved as {gif_filename}")

