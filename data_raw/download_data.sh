#!/bin/bash
# Downloads the ten Kaggle archives used in paper 1 into data_raw/kaggle/ (names as in SHA256SUMS.txt).
# Kaggle's public download endpoint is used; if it asks for a login, download the same datasets with the
# Kaggle CLI (`kaggle datasets download -d <owner>/<slug>`) and rename the zips as below.
# Human Stress Prediction (the Dreaddit corpus) is NOT downloaded: its SAMH rows are attributed by position.
set -e
cd "$(dirname "$0")/kaggle"
get() { curl -L --fail -o "$2" "https://www.kaggle.com/api/v1/datasets/download/$1"; }
get suchintikasarkar/sentiment-analysis-for-mental-health samh.zip
get gargmanas/sentimental-analysis-for-tweets gargmanas_sentimental-analysis-for-tweets.zip
get infamouscoder/depression-reddit-cleaned infamouscoder_depression-reddit-cleaned.zip
get aunanya875/suicidal-tweet-detection-dataset aunanya875_suicidal-tweet-detection-dataset.zip
get kreeshrajani/3k-conversations-dataset-for-chatbot kreeshrajani_3k-conversations-dataset-for-chatbot.zip
get michellevp/predicting-anxiety-in-mental-health-data michellevp_predicting-anxiety-in-mental-health-data.zip
get michellevp/mental-health-dataset-bipolar michellevp_mental-health-dataset-bipolar.zip
get neelghoshal/reddit-mental-health-data neelghoshal_reddit-mental-health-data.zip
get sahasourav17/students-anxiety-and-depression-dataset sahasourav17_students-anxiety-and-depression-dataset.zip
get aradhakkandhari/suicidal-mental-health-dataset aradhakkandhari_suicidal-mental-health-dataset.zip
sha256sum -c SHA256SUMS.txt
