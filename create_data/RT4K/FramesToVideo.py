import cv2
import os
import re
import matplotlib.pyplot as plt


def natural_key(filename):
    # This regular expression will extract numbers from the filename
    return [int(text) if text.isdigit() else text for text in re.split(r'(\d+)', filename)]


# Specify the directory containing the frames (images)
frames_dir = "/Users/giuliadangelo/workspace/data/rotations_dataset_h5/images/test/"

# Get list of all the folders in the directory and sort it
folders = sorted([f for f in os.listdir(frames_dir) if os.path.isdir(os.path.join(frames_dir, f))], key=natural_key)

for folder in folders:
    # Get the list of all image files in the directory and sort them numerically
    frames = sorted([f for f in os.listdir(frames_dir+folder) if f.endswith('.png') or f.endswith('.jpg')], key=natural_key)

    # Read the first frame to get the width and height
    first_frame = cv2.imread(os.path.join(frames_dir+folder, frames[0]))
    height, width, layers = first_frame.shape

    # Define the codec and create a VideoWriter object (use 'mp4v' for .mp4 output)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = 30  # Frames per second
    # Specify the output video file name and format
    output_video_path = '/Users/giuliadangelo/workspace/data/rotations_dataset_h5/videos/test/'+folder+'.mp4'
    video_writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    # Loop through all frames and write them to the video
    for frame_name in frames:
        frame_path = os.path.join(frames_dir+folder, frame_name)
        frame = cv2.imread(frame_path)
        video_writer.write(frame)

    # Release the video writer
    video_writer.release()

    print(f"Video saved as {output_video_path}")