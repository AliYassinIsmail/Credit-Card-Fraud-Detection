import pandas as pd
from sklearn.model_selection import train_test_split

target="Class"
files={
    "train.csv":"train_sample.csv",
    "val.csv":"val_sample.csv",
    "test.csv":"test_sample.csv"
    
}
for in_files, out_files in files.items():
    df = pd.read_csv(in_files )
    
  
    _, sample_df = train_test_split(
    df,
    stratify=df[target],
    test_size=0.1,
    random_state=19
    
    )
    
    sample_df.to_csv(out_files,index=False)
