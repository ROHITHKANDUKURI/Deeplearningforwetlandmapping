
import json, os

json_path = r'C:\Users\ganes\Downloads\Arcticnet-master-20260407T111112Z-3-001\Arcticnet-master\planetInfo.json'
planet_imagery = r'C:\Users\ganes\Downloads\Arcticnet-master-20260407T111112Z-3-001\dataInNeed\PlanetImagery'
landsat8 = r'C:\Users\ganes\Downloads\Arcticnet-master-20260407T111112Z-3-001\dataInNeed\Landsat8'

with open(json_path, 'r') as f:
    data = json.load(f)

data['imageRGBfilenames'] = [
    os.path.join(planet_imagery, os.path.basename(p))
    for p in data['imageRGBfilenames']
]

data['depthImgFilename'] = os.path.join(landsat8, os.path.basename(data['depthImgFilename']))

with open(json_path, 'w') as f:
    json.dump(data, f)

print('Done')
print('Sample:', data['imageRGBfilenames'][0])
print('Depth:', data['depthImgFilename'])
