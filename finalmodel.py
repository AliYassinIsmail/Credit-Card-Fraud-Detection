from models import models 
import pandas as pd
import argparse
import json
parse=argparse.ArgumentParser(description="fraud detictoin")
parse.add_argument("data",help="input the data uou want  to evaluate",type=str,default="test_sample.csv")
args=parse.parse_args()
with  open("json.json","r") as f:
    config=json.load(f)
x=models(c=config)
x.train_all_models(args.data)
