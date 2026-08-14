import kagglehub 
import pandas as pd
'''
python3 -m venv venv                                          6s 12:49:15 AM
source venv/bin/activate                                      6s 12:53:18 AM
pip install kagglehub :)
'''

#blastchar is the author, the other thing is the name of the dataset.
path = kagglehub.dataset_download("blastchar/telco-customer-churn")
#path gives folder path now we put the file name with it to read it.
df = pd.read_csv(path +  "/WA_Fn-UseC_-Telco-Customer-Churn.csv")
print(df.head())
print(df.shape)

print("Path to dataset files:", path)