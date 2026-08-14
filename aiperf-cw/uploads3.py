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
    folder_averages = f"summary/averaged"
    folder_insights = f"summary/insights"
    folder_runs = f"runs"

    s3 = boto3.client('s3')
    abs_file = os.path.abspath(file)
    print (f"{file, abs_file}")

    if (filetype == f"metadata"):
         s3.upload_file(str(abs_file), s3_bucket, f"{folder_metadata}/{file}")
         print(f"Uploaded to s3://{s3_bucket}/{folder_metadata}/{file}") 
    elif (filetype == f"averages"):
         s3.upload_file(str(abs_file), s3_bucket, f"{folder_averages}/{file}")
         print(f"Uploaded to s3://{s3_bucket}/{folder_averages}/{file}")    
    elif (filetype == f"runs"):
         s3.upload_file(str(abs_file), s3_bucket, f"{folder_runs}/{file}")
         print(f"Uploaded to s3://{s3_bucket}/{folder_runs}/{file}")
    elif (filetype == f"insights"):
         s3.upload_file(str(abs_file), s3_bucket, f"{folder_insights}/{file}")
         print(f"Uploaded to s3://{s3_bucket}/{folder_runs}/{file}")
    else : 
         print ("Error: filetype needs to be one of metadata/averages/runs keyword")

    return

def main():
    if len(sys.argv) < 2:
        print("Error: Missing run_id_val argument.")
        print("Usage: sudo python3 upload_s3.py <run_id_val>")
        sys.exit(1)

    run_id = sys.argv[1]

    upload_results_to_s3("metadata", f"{run_id}_metadata.json")
    upload_results_to_s3("averages", f"{run_id}_averaged.csv")

#    upload_results_to_s3("runs", f"{run_id}_rundata.csv")
#    upload_results_to_s3("insights", f"{run_id}_insights.csv")

if __name__ == "__main__":
    main()

