import torch 

class NumberDataset(torch.utils.data.Dataset):
    def __init__(self): # this is where we define the data
        self.data = torch.tensor([[1.0,2.0,3.0,4.0,5.0,6.0], [1.2,5.6,10.1,4.6,1.2,2.1]])
        self.output = torch.tensor([[0.5],[0.5]])
    
    def __len__(self): # this is where we define the length of the data
        return len(self.data) # just the number of examples
    
    def __getitem__(self, idx): # this is where we define the data at a specific index
        return self.data[idx], self.output[idx] #this is all you need for this 
