import json

with open(r".\dog and cat.v1i.coco\valid\_annotations.coco.json") as f:
    data = json.load(f)

print(data.keys())

dog_ID = [category["id"] for category in data["categories"] if category["name"]=="dog"]
print(dog_ID)

new_annotaitons = [annotation for annotation in data["annotations"] if annotation["category_id"] in dog_ID]

print(len(new_annotaitons))

new_data = data
new_data["annotations"] = new_annotaitons
new_data["categories"] = [{
            "id": dog_ID[0],
            "name": "dog",
            "supercategory": "none"
        }]

print(new_data["categories"])

with open(r"dog and cat.v1i.coco/valid/filtered_annotations.json", "w") as f:
    json.dump(data, f)