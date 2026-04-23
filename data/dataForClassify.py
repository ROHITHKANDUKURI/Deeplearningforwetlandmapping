from .data import grantXdataset
import shapefile
import os.path as osp
from pyproj import Proj, transform
import numpy as np
import cv2
import random
import math


class grantXdatasetForClassify(grantXdataset):
    """input and label image dataset"""

    def __init__(self, root, cropSize, imageRGBfilenames, rgbContours, rgbXYWHCR, depthImgFilename, depthXYWHCR,
                 stride=1):
        super(grantXdatasetForClassify, self).__init__(root, cropSize, 'train0',
                                                       imageRGBfilenames, rgbContours, rgbXYWHCR,
                                                       depthImgFilename, depthXYWHCR)

        self.stride = stride

        # extract target the shapes in Extent
        sf = shapefile.Reader(osp.join(root, "Extent/Extent.shp"))
        # every image's shape to extract
        shape = sf.shape(0).points
        input_projection = Proj(init="epsg:4326")
        output_projection = Proj(init="epsg:32610")

        newShape = []
        for point in shape:
            newShape.append(transform(input_projection, output_projection, point[0], point[1]))
        shape = newShape

        originX = min([x[0] for x in shape])
        originY = max([x[1] for x in shape])
        pixelWidth = 20
        pixelHeight = -20

        cols = int(round((max([x[0] for x in shape]) - originX) / pixelWidth))
        rows = int(round((min([x[1] for x in shape]) - originY) / pixelHeight))

        # shape contour in image and draw it at ORIGINAL resolution
        self.XY = np.array([originX, originY])
        # Original pixel sizes for geo-coordinate conversion (NEVER changes)
        self.pWH_orig = np.array([pixelWidth, pixelHeight])

        shapeCnt = [np.array([(np.array(pt) - self.XY) / self.pWH_orig for pt in shape], dtype=np.int32)]

        drawing = np.zeros([rows, cols], np.uint8)
        cv2.drawContours(drawing, shapeCnt, 0, 1, cv2.FILLED)

        print("generating all centers in (cols, rows) with stride={}".format(stride))

        if stride <= 1:
            # Original behavior: every non-zero pixel
            all_centers = np.transpose(np.nonzero(drawing), (1, 0))  # shape: (N, 2), each row is (row, col)
            self.center_orig = all_centers  # original pixel coords for geo conversion
            self.center = all_centers       # same as orig when no stride

            # Output map dimensions = original
            out_rows = rows
            out_cols = cols
            self.pWH = np.array([pixelWidth, pixelHeight])
        else:
            # Stride-based subsampling:
            # Sample every stride-th pixel from the extent mask
            centers_orig = []
            centers_out = []
            for r in range(0, rows, stride):
                for c in range(0, cols, stride):
                    if drawing[r, c] == 1:
                        centers_orig.append([r, c])               # original pixel position
                        centers_out.append([r // stride, c // stride])  # dense output position

            self.center_orig = np.array(centers_orig)  # for geo-coordinate conversion
            self.center = np.array(centers_out)         # for output array indexing

            # Output map dimensions (smaller by stride factor)
            out_rows = math.ceil(rows / stride)
            out_cols = math.ceil(cols / stride)
            # Output pixel sizes (larger to cover the stride)
            self.pWH = np.array([pixelWidth * stride, pixelHeight * stride])

        self.RC = [out_rows, out_cols]

        # Store extent info for GeoTIFF writing
        self.extentXYWHCR = [originX, originY, self.pWH[0], self.pWH[1], out_cols, out_rows]

        total_in_mask = int(np.sum(drawing))
        print("generating finished: {} centers selected out of {} total mask pixels (stride={})".format(
            len(self.center), total_in_mask, stride))

        return

    def __getitem__(self, index):
        """
        :param index:
        :return:
        image: np.array:
        coordinate: np.array:
        imageFlag: bool: indicate if this image should be used
        """
        # gene shape by center
        testShape = []

        # Output coordinate for indexing the result arrays (uses strided/dense coords)
        centerImg = np.array([self.center[index, 1], self.center[index, 0]])

        # Geo-coordinate for crop extraction (uses ORIGINAL pixel coords, never strided)
        center_geo = self.center_orig[index, :][::-1] * self.pWH_orig + self.XY

        testShape.append((center_geo[0] - self.cropSize / 2, center_geo[1] + self.cropSize / 2))
        testShape.append((center_geo[0] + self.cropSize / 2, center_geo[1] + self.cropSize / 2))
        testShape.append((center_geo[0] + self.cropSize / 2, center_geo[1] - self.cropSize / 2))
        testShape.append((center_geo[0] - self.cropSize / 2, center_geo[1] - self.cropSize / 2))

        # judge in which rgbcontour
        shapeInImg = []
        for j, rgbCnt in enumerate(self.rgbContours):
            for cnt, pt in enumerate(testShape):
                if cv2.pointPolygonTest(rgbCnt, pt, False) < 0:
                    break
                if cnt == 3:
                    shapeInImg.append(j)

        # extract it
        if shapeInImg:
            image1, image2 = self.imgInPolygon(random.choice(shapeInImg), testShape, (self.cropSize, )*2)

            # return the image with coordinate
            # if not in any rgbcontour, return with -1s
            return {'image1': image1,
                    'image2': image2,
                    'coordinate': centerImg,
                    'imageFlag': True}
        else:
            return {'image1': np.zeros((3, self.cropSize, self.cropSize)),
                    'image2': np.zeros((3, self.cropSize, self.cropSize)),
                    'coordinate': centerImg,
                    'imageFlag': False}

    def __len__(self):
        return self.center.shape[0]