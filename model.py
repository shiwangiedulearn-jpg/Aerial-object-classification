import torch
import torch.nn as nn

#output dimension a convolutional filters= (N-F+2P)/S + 1
class AerialModel(nn.Module):
    def __init__(self):
        super(AerialModel, self).__init__()
        self.conv1= nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.conv2= nn.Conv2d(in_channels=16, out_channels= 32, kernel_size=3, stride=1, padding=1)
        self.conv3= nn.Conv2d(in_channels=32, out_channels= 64, kernel_size=3, stride=1, padding=1)

        self.relu= nn.ReLU()
        self.pool= nn.MaxPool2d(kernel_size=2, stride=2)

        self.adaptive_pool= nn.AdaptiveAvgPool2d((1,1))
        self.flatten= nn.Flatten()
        self.fc= nn.Linear(in_features=64, out_features=2)

    def forward(self, x):
        x= self.conv1(x)
        x= self.relu(x)
        x= self.pool(x)

        x= self.conv2(x)
        x= self.relu(x)
        x= self.pool(x)

        x= self.conv3(x)
        x= self.relu(x)
        x= self.pool(x)

        x= self.adaptive_pool(x)
        x= self.flatten(x)
        x= self.fc(x)
        return x


