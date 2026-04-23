import os
from os.path import join
import time
import numpy as np
import cv2
import yaml
from addict import Dict
from osgeo import gdal
import torch

from data.data import grantXdatasetGene
from data.dataForClassify import grantXdatasetForClassify

def main():
    config = "config/config_fuse.yaml"
    CONFIG = Dict(yaml.load(open(config), Loader=yaml.SafeLoader))

    # Dataset
    _, datasetTest = grantXdatasetGene(CONFIG.ROOT, CONFIG.CROPSIZE)
    stride = CONFIG.get('STRIDE', 1)

    print(f"Generating input RGB TIFF with stride={stride}")

    datasetClassify = grantXdatasetForClassify(CONFIG.ROOT, CONFIG.CROPSIZE,
                                               datasetTest.imageRGBfilenames,
                                               datasetTest.rgbContours,
                                               datasetTest.rgbXYWHCR,
                                               datasetTest.depthImgFilename,
                                               datasetTest.depthXYWHCR,
                                               stride=stride)

    batch_size = CONFIG.get('MAP_BATCH_SIZE', 32)
    dataloader = torch.utils.data.DataLoader(
        dataset=datasetClassify,
        batch_size=batch_size,
        num_workers=CONFIG.NUM_WORKERS,
        shuffle=False
    )

    rows, cols = datasetClassify.RC
    rgbMap = np.zeros((3, rows, cols), dtype=np.uint8)

    batches = len(dataloader)
    startTime = time.time()

    print("Extracting center pixels from dataset...")

    with torch.no_grad():
        for i, data in enumerate(dataloader):
            flags = data['imageFlag'].tolist()
            if not any(flags):
                continue
                
            images1 = data['image1']
            coordinates = data['coordinate'].tolist()

            # The raw Planet imagery is 16-bit reflectance (values typically 0 - 3000)
            # Scale it to 0-255 for the output TIFF
            images1 = torch.clamp((images1 / 3000.0) * 255.0, 0, 255)
            
            # The crop is 224x224. The center pixel is at index 112, 112
            center_pixels = images1[:, :, 112, 112].numpy()

            for flag, coordinate, pixel in zip(flags, coordinates, center_pixels):
                if not flag:
                    continue
                cntCol, cntRow = int(coordinate[0]), int(coordinate[1])
                
                # Assign the center RGB pixel to our map
                rgbMap[:, cntRow, cntCol] = pixel

            costTime = time.time() - startTime
            if (i+1) % 50 == 0:
                print("process batch ({}/{}), cost sec {}, predict remain sec {}".format
                      (i+1, batches, int(costTime), int(costTime/(i+1)*(batches - (i+1)))))

    # write the tiff image
    originX, originY = datasetClassify.XY
    pixelWidth, pixelHeight = datasetClassify.pWH_orig * float(stride)

    projectionSrc = "PROJCS[\"WGS 84 / UTM zone 10N\",GEOGCS[\"WGS 84\",DATUM[\"WGS_1984\",SPHEROID[\"WGS 84\",6378137,298.257223563,AUTHORITY[\"EPSG\",\"7030\"]],AUTHORITY[\"EPSG\",\"6326\"]],PRIMEM[\"Greenwich\",0,AUTHORITY[\"EPSG\",\"8901\"]],UNIT[\"degree\",0.0174532925199433,AUTHORITY[\"EPSG\",\"9122\"]],AUTHORITY[\"EPSG\",\"4326\"]],PROJECTION[\"Transverse_Mercator\"],PARAMETER[\"latitude_of_origin\",0],PARAMETER[\"central_meridian\",-123],PARAMETER[\"scale_factor\",0.9996],PARAMETER[\"false_easting\",500000],PARAMETER[\"false_northing\",0],UNIT[\"metre\",1,AUTHORITY[\"EPSG\",\"9001\"]],AXIS[\"Easting\",EAST],AXIS[\"Northing\",NORTH],AUTHORITY[\"EPSG\",\"32610\"]]"
    
    if not os.path.exists('testOut'):
        os.makedirs('testOut')
    dst_filename = 'testOut/input_RGB.tiff'

    x_pixels = cols
    y_pixels = rows

    driver = gdal.GetDriverByName('GTiff')
    geotif = driver.Create(
        dst_filename,
        x_pixels,
        y_pixels,
        3,
        gdal.GDT_Byte, )

    geotif.SetGeoTransform((
        originX,  # 0
        pixelWidth,  # 1
        0,  # 2
        originY,  # 3
        # Invert pixelHeight for standard north-up image rendering
        0,  # 4
        -pixelHeight))

    geotif.SetProjection(projectionSrc)
    geotif.GetRasterBand(1).WriteArray(rgbMap[0, ...].astype(np.uint8))
    geotif.GetRasterBand(2).WriteArray(rgbMap[1, ...].astype(np.uint8))
    geotif.GetRasterBand(3).WriteArray(rgbMap[2, ...].astype(np.uint8))
    geotif.FlushCache()

    print(f"Done! Created RGB input TIFF at {dst_filename}")

if __name__ == "__main__":
    main()
