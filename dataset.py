from pathlib import Path
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

class AerialDataset(Dataset):
    def __init__(self,folder):
        self.folder = Path(folder)
        self.path_fol= []
        contents = list(self.folder.iterdir())
        for content in contents:
            images= list(content.iterdir())
            for i in range(len(images)):
                if content.name=="bird":
                    img_tup=(0,images[i])
                else:
                    img_tup=(1, images[i])
                
                self.path_fol.append(img_tup)

    def __len__(self):
        return len(self.path_fol)
    def __getitem__(self, index):
        label= self.path_fol[index][0]
        image_path= self.path_fol[index][1]
        img= Image.open(image_path)
        img= img.convert("RGB")
        num_img= np.array(img)
        trans_img=np.transpose(num_img, (2,0,1))
        tensor_img= torch.tensor(trans_img)
        tensor_img= tensor_img.float()
        tensor_img= tensor_img/255
        return (label,tensor_img)
    
dataset= AerialDataset("data/train")
train_loader = DataLoader(
    dataset,
    batch_size= 32,
    shuffle= True
)
# print(len(dataset))
# label, tensor_img= dataset[0]
# print(tensor_img.shape)
# print(tensor_img.type())
# print(tensor_img.dtype)
# print(tensor_img.min())
# print(tensor_img.max())
for batch in train_loader:
    labels, images= batch
    print(labels.shape)
    print(images.shape)
    print(images.dtype)
    print(labels.dtype)
    break

