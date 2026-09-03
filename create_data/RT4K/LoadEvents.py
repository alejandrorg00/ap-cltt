'''

This code is part of the IEBCS repository.
Please refer to that repository for futher details.

https://github.com/neuromorphicsystems/IEBCS

# Joubert Damien, 03-02-2020

ICNS Event Based Camera Simulator

Available in Matlab and Python.
'''




import numpy as np
import pandas as pd
import struct
import matplotlib.pyplot as plt
import cv2
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.font_manager import FontProperties
from datetime import datetime
# import loris

fontP = FontProperties()
fontP.set_size('small')
import struct
import sys
sys.path.append("../../src")
import cv2
import matplotlib.pyplot as plt
fourcc = cv2.VideoWriter_fourcc('M', 'J', 'P', 'G')
import torch
import os
from natsort import natsorted

# load a .dat file
def load_dat_file(path):
    # Open the file in read mode
    with open(path, 'rb') as file:
        # Read the file as binary data
        data = file.read()
    return data


def load_dat_event(filename, start=0, stop=-1, display=False):
    """ From IEBCS repository:
        `Load .dat event.
        Warning: only tested on the VGA sensor on V2 Prophesee event
        Args:
            filename: Path of the .dat file
            start: starting timestamp (us)
            stop: if different than -1, last timestamp
            display: display file infos
        Returns:
             ts, x, y, pol numpy arrays of timestamps, position and polarities
     """
    f = open(filename, 'rb')
    if f == -1:
        print("The file does not exist")
        return
    else:
        if display: print("Load DAT Events: " + filename)
    l = f.readline()
    all_lines = l
    while l[0] == 37:
        p = f.tell()
        if display: print(l)
        l = f.readline()
        all_lines = all_lines + l
    f.close()
    all_lines = str(all_lines)
    f = open(filename, 'rb')
    f.seek(p, 0)
    evType = np.uint8(f.read(1)[0])
    evSize = np.uint8(f.read(1)[0])
    p = f.tell()
    l_last = f.tell()
    if start > 0:
        t = np.uint32(struct.unpack("<I", bytearray(f.read(4)))[0])
        dat = np.uint32(struct.unpack("<I", bytearray(f.read(4)))[0])
        while t < start:
            p = f.tell()
            t = np.uint32(struct.unpack("<I", bytearray(f.read(4)))[0])
            dat = np.uint32(struct.unpack("<I", bytearray(f.read(4)))[0])

    if stop > 0:
        t = np.uint32(struct.unpack("<I", bytearray(f.read(4)))[0])
        dat = np.uint32(struct.unpack("<I", bytearray(f.read(4)))[0])
        while t < stop:
            l_last = f.tell()
            t = np.uint32(struct.unpack("<I", bytearray(f.read(4)))[0])
            dat = np.uint32(struct.unpack("<I", bytearray(f.read(4)))[0])
    else:
        l_last = f.seek(0, 2)

    num_b = (l_last - p) // evSize * 2
    f.close()
    data = np.fromfile(filename, dtype=np.uint32, count=num_b, offset=p)
    ts = data[::2]
    v = 0
    ind = all_lines.find("Version")
    if ind > 0:
        v = int(all_lines[ind+8])
    if v >= 2:
        x_mask = np.uint32(0x00007FF)
        y_mask = np.uint32(0x0FFFC000)
        pol_mask = np.uint32(0x10000000)
        x_shift = 0
        y_shift = 14
        pol_shift = 28
    else:
        x_mask = np.uint32(0x00001FF)
        y_mask = np.uint32(0x0001FE00)
        pol_mask = np.uint32(0x00020000)
        x_shift = 0
        y_shift = 9
        pol_shift = 17
    x = data[1::2] & x_mask
    x = x >> x_shift
    y = data[1::2] & y_mask
    y = y >> y_shift
    pol = data[1::2] & pol_mask
    pol = pol >> pol_shift
    if len(ts) > 0:
        if display:
            print("First Event: ", ts[0], " us")
            print("Last Event: ", ts[-1], " us")
            print("Number of Events: ", ts.shape[0])
    return ts, x, y, pol




# main
if __name__ == "__main__":
    data = 'test'

    #file name
    path_events = '/Users/giuliadangelo/workspace/data/rotations_dataset_h5/events/'+data+'/'
    path_evframes= '/Users/giuliadangelo/workspace/data/rotations_dataset_h5/evframes/'+data+'/'
    videofld = '/Users/giuliadangelo/workspace/data/rotations_dataset_h5/videos/'+data+'/'


    objs = [f for f in os.listdir(path_events) if os.path.isfile(os.path.join(path_events, f))]
    objs = natsorted(objs)
    num_frames_obj = 180
    # Natural sorting
    cnt = 0
    for obj in objs:
        filename = path_events+obj
        ts, x, y, p = load_dat_event(filename)
        twframe = ts.max()/num_frames_obj #Hz it was 1000
        tw=twframe
        fps=60.0
        ts = ts-ts[0]

        #save npy
        ev = np.column_stack((x, y, p, ts)).astype(np.float64)
        # np.save(pathfld+name_file.split(".")[0]+'.npy', ev)

        #make dir for obj
        os.makedirs(path_evframes+obj.split('ev')[0], exist_ok=True)

        #window
        evwindow = torch.zeros((y.max()+1, x.max()+1), dtype=torch.uint64)
        for e in ev:
            evwindow[int(e[1])][int(e[0])]=255
            # plt.imshow(evwindow)
            # plt.show()
            if e[3]>=tw:
                plt.imsave(path_evframes+obj.split('ev')[0]+'/'+str(cnt)+'.png', evwindow, cmap='jet')
                plt.imshow(evwindow)
                plt.draw()
                plt.pause(0.001)
                tw+=twframe
                evwindow = torch.zeros((y.max() + 1, x.max() + 1), dtype=torch.uint64)
                cnt+=1



    cap = cv2.VideoCapture(videofld)
    if not cap.isOpened():
        print(f"Error: Could not open video {videofld}")
    # Get total number of frames
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # Get the frames per second (FPS)
    fps = cap.get(cv2.CAP_PROP_FPS)
    # Calculate duration in seconds
    duration = total_frames / fps if fps > 0 else 0





print('end')


print('end')

