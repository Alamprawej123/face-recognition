import pandas as pd

class ReportGenerator:

    def __init__(self):

        self.records=[]

    def add(self,
            image,
            cluster,
            confidence):

        self.records.append({

            "Image":image,

            "Cluster":cluster,

            "Confidence":confidence

        })

    def save(self,
             filename="results.csv"):

        df=pd.DataFrame(self.records)

        df.to_csv(
            filename,
            index=False
        )

        print("CSV Saved :",filename)