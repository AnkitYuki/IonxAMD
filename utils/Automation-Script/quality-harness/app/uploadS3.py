#!/usr/bin/env python3

import boto3
import os
import sys

#from datetime import datetime

def upload_results_to_s3(filetype, file):
    """
    uploads to S3 named bucket/folder/filetype/file
    """

    s3_bucket = f"cw-genai-bm-results"
    folder_metadata = f"summary/metadata"
    folder_averages = f"quality/averaged"
    folder_insights = f"quality/insights"
    folder_rundata  = f"quality/rundata"

    s3 = boto3.client('s3')
    abs_file = os.path.abspath(file)
    base_file = os.path.basename(file)
    print (f"{file, abs_file, base_file}")

    if (filetype == f"metadata"):
         s3.upload_file(str(abs_file), s3_bucket, f"{folder_metadata}/{base_file}")
         print(f"Uploaded to s3://{s3_bucket}/{folder_metadata}/{base_file}") 
    elif (filetype == f"averages"):
         s3.upload_file(str(abs_file), s3_bucket, f"{folder_averages}/{base_file}")
         print(f"Uploaded to s3://{s3_bucket}/{folder_averages}/{base_file}")    
    elif (filetype == f"rundata"):
         s3.upload_file(str(abs_file), s3_bucket, f"{folder_rundata}/{base_file}")
         print(f"Uploaded to s3://{s3_bucket}/{folder_rundata}/{base_file}")
    elif (filetype == f"insights"):
         s3.upload_file(str(abs_file), s3_bucket, f"{folder_insights}/{base_file}")
         print(f"Uploaded to s3://{s3_bucket}/{folder_insights}/{base_file}")
    else : 
         print ("Error: filetype needs to be one of metadata/averages/runs keyword")

    return

def main():
    if len(sys.argv) < 2:
        print("Error: Missing run_id_val argument.")
        print("Usage: sudo python3 upload_s3.py <run_id_val>")
        sys.exit(1)

    run_id = sys.argv[1]

#   print(f"Uploaded to {run_id}_metadata.json")
    upload_results_to_s3("metadata", f"outputs/results/{run_id}_metadata.json")
    upload_results_to_s3("averages", f"outputs/results/{run_id}_averaged.csv")
    upload_results_to_s3("rundata", f"outputs/results/{run_id}_rundata.csv")
    upload_results_to_s3("insights", f"outputs/reports/{run_id}_report.pdf")
    upload_results_to_s3("insights", f"outputs/reports/{run_id}_hallucination_heatmap.png")

if __name__ == "__main__":
    main()

