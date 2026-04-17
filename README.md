# Building Detection U-Net

This repository contains PyTorch-based Deep Learning pipelines designed to extract building footprints from high-resolution aerial imagery.

To improve the performance of the baseline model changes to the learning rate scheduler and especially the data augmentations were made.

(Clarification: The heavy focus on data augmentations is in part caused by a last minute pivot in application. Inspired by [Guyot et al. 2021](https://doi.org/10.1016/j.jasrep.2021.103027) I first attempted predicting potential archaeological sites from DEMs. However, the labels derrived from the bavarian [Denkmalatlas](https://geoportal.bayern.de/denkmalatlas/) proved to be too inaccurate for DL purposes. In conjunction with the low signal-to-noise ratio of the elevation indices used all versions of the model produced little meaningful results and large amounts of overfitting. I tried fighting the overfitting for a long time before eventually giving up and switching to a more promising application where the premise is less flawed and changes to the model architecture can actually make a difference.)

# What the models have in common
## Data
### Data sources

[RGB imagery](https://geodaten.bayern.de/opengeodata/OpenDataDetail.html?pn=dop40)

For larger areas the Bayerische Vermessungsverwaltung doesn't offer the TIFFs directly, but instead a .meta4 file. This is essentially a XML containing the download links for all the tiff tiles in the area. The files were than mass downloaded using the dataprep notebook.


[Building footprint shapefiles](https://geodaten.bayern.de/opengeodata/OpenDataDetail.html?pn=hausumringe)

The buildings footprints for the districts of Lower Franconia, Upper Franconia and Middle Franconia were downloaded manually as zipped shapefiles.

### Data preparation

1. The script reads out the download links from the .meta4 file and downloads the RGB TIFF files into the appropriate directory. To speed up the process multiple workers were used.
2. To reduce GPU downtime by improving data loader speeds, the original images were converted into Cloud-Optimized GeoTIFFs (COGs). Standard TIFFs store data sequentially in horizontal rows. If the model requests a small square crop, the system is forced to read the entire width of every intersecting row into memory. COGs solve this by structuring the data internally as a grid of tiles, allowing the system to read only the specific tiles that overlap the requested area. In practice, however, this didn't make much of a difference as the original tiffs weren't that big to begin with.
3. The building footprint shapefiles were rasterised and saved as heavily compressed binary tiffs so they could be used as labels.

## The data loader and dataset.

To ensure the single-GPU setup remains constantly fed, the loader utilizes 15 persistent CPU workers with pinned memory, processing and transferring the data in batches of 128 with a standard prefetch size of 2.
The Data loader of all the models randomly crops a 256x256 tile out of each TIFF. Should a tile not contain any buildings it tries again up to 10 times in total. If none of the 10 crops contain buildings there is a 10% chance the empty tile will be left in the training data. This is supposed to keep the model from defaulting to just guessing "no building here" everywhere without completely ignoring the unpopulated areas in the cities administrative boundaries completely. 

Additionally all models employ basic vertical and horizontal flips for light data augmentation.

## The model

### Backbone

The model itself is a smp.Unet using a ReNet-18 encoder pretrained on ImageNet as its backbone. Since it comes with a basic "understanding" of textures and edges in RBG images already this should speed up the training of the model.

The model takes in the 3 channels of the RGB imagery and compresses them in the decoder section of the Unet. In each layer the resolution is reduced but new channels are created highlighting more and more mathematical features. The decoder then scales these images back up, combining the mathematical features with the higher resolution data they were derived from. In the end the network returns a single channel of logits and hands them to the loss function.

## Optimizer and loss

### Loss Function

The models use a hybrid between Binary Cross Entropy and Dice loss. 
The dice loss operates similarly to IoU and evaluates the overlap between the predicted features and the labelled features. The BCE instead penalizes uncertain predictions on individual pixels. 
Essentially the dice loss gets the model to detect the buildings and the BCE makes it get the shape right.

### Optimizer

The models use the AdamW optimizer, which applies a strict mathematical penalty (weight decay) to keep the network's internal weights small. This stops the model focusing too much on any specific feature and overfitting in the process. 

It also applies different learning speeds to the encoder and the decoder. The encoder is updated much more carefully in order to protect the pretrained weights it comes with.

### 

# What was adjusted between the models

### Learning Rate

Basic Model: Constant

Medium Model: Cosine Annealing

Fancy Model: Cosine Annealing with Warm Restarts

### Augmentations

Basic Model:

Medium Model:

Fancy Model:

## Discussion
