## Project Organization

This document explains details about epiTCR project organization, ie. description about all folders and files of the project. This is for further exploration on epiTCR.

    ├── README.md                                       <- Instruction for instant use of epiTCR
    ├── data
    │   ├── final_data                                   <- Preprocessed data
    │   │   │
    │   │   ├── final_with_hla_converted.csv               <- Preprocessed data with HLA  & Converted to pseudo sequence
    │   │   │
    │   │   └── final_without_hla.csv                     <- Preprocessed data without HLA 
    |   |
    │   ├── subsampling                            <- set 10 time samplings on epiTCR, ATMTCR and NetTCR data
    │   │
    │   ├── hla_pseudosequence                                                                     
    │   │   └── hla_with_pseudosequence.csv                    <- Converted to pseudo sequence with HLA 
    |   |
    │   ├── non_overlapping_peptides                             
    │   │   │
    │   │   ├── with_mhc                                 <- Preprocessed unseen data with MLC
    │   │   │                                           
    │   │   └── without_mhc                              <- Preprocessed unseen data with MLC
    │   │
    │   ├── predictions_dominant_peptides                        <- 7 Dominant peptide prediction on full data   
    │   │
    │   ├── predictions_epitcr                             
    │   │   │
    │   │   ├── full_test_set                             <- epiTCR prediction with full testset
    │   │   │
    │   │   ├── with_mhc                                 <- epiTCR prediction with trained model on 9 testsets
    │   │   │                                                                                     
    │   │   └── without_mhc                              <- epiTCR prediction with trained model on 15 testsets 
    │   │
    │   ├── predictions_baselines                             
    │   │   │
    │   │   ├── ATMTCR                                  <- ATM-TCR prediction with trained and re-train models on 15 testsets
    │   │   │
    │   │   ├── Imrex                                   <- Imrex prediction with trained model on 15 testsets
    │   │   │                                           
    │   │   ├── NetTCR                                  <- NetTCR prediction with trained and re-trained models on 15 testsets
    │   │   │                                           
    │   │   ├── pMTnet                                  <- pMTnet prediction with trained model on 9 testsets 
    |   │   │  
    |   |   └── performance                            
    |   │      │
    |   │      ├── ATMTCR                               <- ATM-TCR performance metrics with trained and re-train models on 15 testsets
    |   │      │
    |   │      ├── Imrex                                <- Imrex performance metrics with trained model on 15 testsets
    |   │      │                                        
    |   │      ├── NetTCR                               <- NetTCR predperformance metricsiction with trained and re-trained models on 15 testsets   
    │   │      │                              
    |   │      └── pMTnet                               <- pMTnet performance metrics with trained model on 9 testsets 
    │   │
    │   ├── random_samples                            
    │   │   │
    │   │   ├── epiTCR                                  <- epiTCR get randomly generated data for runtime benchmark
    │   │   │
    │   │   ├── Imrex                                   <- Imrex get randomly generated data for runtime benchmark
    │   │   │                                           
    │   │   ├── NetTCR                                  <- NetTCR get randomly generated data for runtime benchmark
    │   │   │                                           
    │   │   └── pMTnet                                  <- pMTnet get randomly generated data for runtime benchmark
    │   │
    │   ├── runtime_data                                 <- prepare data for runtime benchmark
    │   │  
    │   ├── subsampling_inputs                        <- prepare data for 10-time subsampling benchmark
    │   │
    │   ├── similarity                                                                                                   
    │   │   └── epitope_levenshtein_matrix.csv                  <- Matrix similarity of epitope sequences using measure LV
    │   │
    │   ├── split_data                                   <- Observations splitted for different analysis
    │   │   │                                                                                     
    │   │   ├── with_mhc                                 <- Observations splitted into nine test sets with MHC
    │   │   │                                           
    │   │   └── without_mhc                              <- Observations splitted into 15 test sets without MHC
    │   │
    │   └── test                                            
    │       └── output                                  <- Prediction output 
    │
    ├── models                                          <- epiTCR trained models
    │
    ├── secondary_analysis                              <- Secondary analyses for the manuscript, incl. similarity, dominant peptides, and neoantigens
    │
    ├── src      
    │   ├── subsampling                            <- python scripts for get 10 time-subsampling; benchmark with epiTCR, ATMTCR and NetTCR data
    │   │                                     
    │   ├── benchmark                                   
    │   │   │                                           
    │   │   ├── compare_baselines_roc.py                   <- Python scripts for epiTCR benchmark
    │   │   │                                           
    │   │   ├── compare_with_mhc.py                       <- Python scripts for epiTCR-MHC benchmark
    │   │   │                                           
    │   │   └── runtime_benchmark.py                              <- Python scripts for runtime benchmark
    │   │
    │   ├── epitope_similarity                           <- Calculate similarity of epitope sequences using measure LV
    │   │
    │   ├── hla_pseudosequence                         <- Convert hla to pseudo sequence
    │   │
    │   ├── dominant_peptide_models                       <- Python scripts for training individual models for seven dominant peptides
    │   │
    │   ├── unseen_epitope_model                         
    │   │   │
    │   │   ├── train_unseen_epitopes.py                              <- Main module of epiTCR on unseen data
    │   │   │                                                                             
    │   │   └── predict_unseen_epitopes.py                             <- LModule for epiTCR pre-trained model on unseen data
    │   │
    │   ├── modules                                     <- Libraries for model training, evaluation and prediction
    │   │   │
    │   │   ├── model.py                                <- Libary for training models
    │   │   │         
    │   │   ├── plot.py                                 <- Library for visualization in model evaluation
    │   │   │                                           
    │   │   ├── processor.py                            <- Library for data representation
    │   │   │                                                                             
    │   │   └── utils.py                                <- Library for sequence processing
    │   │
    │   ├── predict_full_test                            
    │   │   │                                           
    │   │   ├── predict_with_mhc.py                              <- Scripts for full prediction on observations with MHC
    │   │   │                                           
    │   │   └── predict_without_mhc.py                           <- Scripts for full prediction on observations without MHC 
    │   │
    │   ├── evaluate_baselines                                 <- Scripts for performance evaluation
    │   │
    │   └── split_data                                
    │       │                                           
    │       ├── split_data_with_mhc.py                     <- Scripts for data generation into nine test sets with MHC
    │       │                                           
    │       └── split_data_without_mhc.py                  <- Scripts for data generation into 15 test sets without MHC
    │
    ├── requirements.txt                            <- Requirements file for reproducing the analysis environment
    │
    ├── epiTCR.py                                       <- Main module of epiTCR
    │                                                   
    └── predict.py                                      <- Module for epiTCR pre-trained model
