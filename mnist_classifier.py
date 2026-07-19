import torch 
print("torch_version :",torch.__version__)
print("cud_avialable :",torch.cuda.is_available())

from torchvision import datasets
from torchvision.transforms import ToTensor

#Download and train data

train_data = datasets.MNIST(
    root= "data", # saves the data in the data name folder in the folder
    train = True, #loads 60000 images for the training
    download=True, #downloads the data
    transform = ToTensor()
)

#download and test the data

test_data = datasets.MNIST(
    root= "data", # saves the data in the data name folder in the folder
    train = False, #loads 60000 images for the training
    download=True, #downloads the data
    transform = ToTensor()
)

print("training the data :", len(train_data))
print("testing the data :", len(test_data))

image, label = train_data[0]

print("Image shape:", image.shape)  #Image shape: torch.Size([1, 28, 28])
print("Label:", label)
print("Image tensor:")
print(image)


import matplotlib.pyplot as plt

plt.imshow(image.squeeze(),cmap = "gray") #image.squeeze() removes the unnecessary channel dimension
plt.title(f"label ;{label}")
plt.show()

from torch.utils.data import DataLoader

#what is a dataloader
#We have 60,000 training images. Instead of giving all 60,000 images to the model at once, we divide them into smaller groups called batches.

train_loader = DataLoader(
    train_data,
    batch_size=64,
    shuffle=True
)

test_loader = DataLoader(
    test_data,
    batch_size=64,
    shuffle=False
)
#he model processes 64 images → calculates loss → updates weights, then moves to the next 64 images.


#inspect one batch

images,labels = next(iter(train_loader)) #iter() creates an iterator so Python can go through the batches one by one.

print("image shape :",images.shape)
print("image_label :",labels.shape)
print('first 10 batches :',labels[:10])

#60,000 images → DataLoader → batches of 64 → model

#One important thing: because we used shuffle=True, the "first batch" can contain different images each time you run the program.
#You don't normally need next(iter(...)) for training. 
# We're only using it now to inspect one batch and understand the data. 
# During training, we'll use a loop like for images, labels in train_loader:.







#Building ANN 
#building your first neural network

import torch.nn as nn

class NeuralNetwork(nn.Module):
    
    def __init__(self):
        super().__init__()
        
        self.flatten = nn.Flatten() # we use falttern bcoz basic fully connected Linear layer expects a 1D list of features.
        #so  28*28 = 784 it converts Before Flatten: [64, 1, 28, 28]
        #After Flatten:  [64, 784]
        
        self.network= nn.Sequential(
        nn.Linear(28 * 28, 128),
        nn.ReLU(),
        nn.Linear(128, 10)
        )
        
    def forward(self, x):
        x = self.flatten(x)
        x = self.network(x) # varcha code madhe jata
        return x #returns final 10 scores

model = NeuralNetwork()
print(model)



#one batch through the untrained model.

images, labels = next(iter(train_loader))
outputs = model(images)

print("Input shape:", images.shape)
print("Output shape:", outputs.shape)

print("\nFirst image output:")
print(outputs[0])

prediction = outputs[0].argmax().item() #rgmax() simply finds the position of the largest score:

print("Model prediction:", prediction)
print("Actual label:", labels[0].item())

#optimizer and loss function
loss_fn = nn.CrossEntropyLoss() #It measures how wrong the model's predictions are.


#The optimizer updates the model's weights so the loss becomes smaller.
optimizer = torch.optim.Adam( 
    model.parameters(), #means all the trainable weights and biases inside our network.
    lr=0.001 #learning rate
)

#TRAINING LOOPS

epochs = 5

for epoch in range(epochs):
    
    model.train()
    
    for images,labels in train_loader:
        
        # # 1. Make predictions
        outputs = model(images)
        
        
        # 2. Calculate loss
        loss = loss_fn(outputs,labels)
        
        # 3. Clear old gradients
        optimizer.zero_grad()
        
        
        # 4. Calculate new gradients
        loss.backward()
        
        # 5. Update weights
        optimizer.step()
        
    print(
        f"Epoch [{epoch + 1}/{epochs}], " #Python counting starts from 0: mhnnun epoch +1 / toal epoch means 1/5,2/5
        f"Loss: {loss.item():.4f}" #4f only disply 4 digits after decimal
    )

model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        total += labels.size(0)

        correct += (predictions == labels).sum().item()


accuracy = 100 * correct / total

print(f"Test Accuracy: {accuracy:.2f}%")