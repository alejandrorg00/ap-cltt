import h5py
import io
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import os

def h5load_data(filename):
    with h5py.File(filename, "r") as f:
        # Print all root level object names (aka keys)
        # these can be group or dataset names
        print("Keys: %s" % f.keys())
        # get first object name/key; may or may NOT be a group
        a_group_key = list(f.keys())[0]

        # get the object type for a_group_key: usually group or dataset
        print(type(f[a_group_key]))

        # If a_group_key is a group name,
        # this gets the object names in the group and returns as a list
        data = list(f[a_group_key])

        # If a_group_key is a dataset name,
        # this gets the dataset values and returns as a list
        data = list(f[a_group_key])
        # preferred methods to get dataset values:
        ds_obj = f[a_group_key]  # returns as a h5py dataset object
        ds_arr = f[a_group_key][()]  # returns as a numpy array
        print(ds_arr)
    return data, ds_arr

def h5load_images(filename,outpath, data):
    with h5py.File(filename, 'r') as h5_file:
        # Assuming the dataset is called 'your_dataset_name'
        image_data = h5_file[data][:]
        cnt=0
        fldcnt=0
        imgcnt=180
        #create first folder
        folder_path = outpath + 'obj' + str(fldcnt) + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
            print(f"Folder '{folder_path}' created successfully!")
        else:
            print(f"Folder '{folder_path}' already exists.")

        #loop over the frames
        for frame in image_data:
            if cnt==imgcnt:
                fldcnt += 1
                folder_path = outpath+'obj'+str(fldcnt)+'/'
                if not os.path.exists(folder_path):
                    os.makedirs(folder_path)
                    print(f"Folder '{folder_path}' created successfully!")
                else:
                    print(f"Folder '{folder_path}' already exists.")
                imgcnt+=180

            # Convert the first image's binary data to an image object
            image = Image.open(io.BytesIO(frame))
            image.save(folder_path+data+str(cnt)+'.png')
            print(str(cnt)+' out of ' + str(image_data.size))
            cnt+=1
            # Display the first image
            # plt.imshow(np.array(image))
            # plt.title("First Image in the Dataset")
            # plt.show()

def checkdata(filename, data):
    with h5py.File(filename, 'r') as h5_file:
        # Assuming 'images' or another dataset contains the data
        dataset = h5_file[data]

        # Print the first 5 elements
        print(dataset[:5])



def checkdatasets(filename):
    with h5py.File(filename, 'r') as h5_file:
        # Print all datasets and groups
        def print_h5_structure(name, obj):
            print(name)

        h5_file.visititems(print_h5_structure)



filename = "/Users/giuliadangelo/workspace/data/rotations_dataset_h5/data.h5"
data = 'test'
# checkdatasets(filename)
# checkdata(filename)

#load data
# [data, ds_arr] = h5load_data(filename)
outpath =  '/Users/giuliadangelo/workspace/data/rotations_dataset_h5/images/'+data+'/'
h5load_images(filename,outpath, data)
#structured the data