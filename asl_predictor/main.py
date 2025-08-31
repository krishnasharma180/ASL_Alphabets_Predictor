import cv2
import mediapipe as mp
import os
import csv

total=0
not_detected=0

# Mediapipe hands

hands=mp.solutions.hands
hands=hands.Hands(static_image_mode=True,max_num_hands=2,min_detection_confidence=0.3)

image_folder=r'C:\Users\Krishna\Desktop\ASL_Alphabet_Predictor\asl\train'
output_csv='landmarks.csv'

# writing in landmarks.csv

with open(output_csv,mode='w',newline="") as f:
    csv_writer=csv.writer(f)

    header=[]
    # adding x,y,z cordinates to header includeing labels
    for i in range(21):
        header+=[f"x{i+1}",f"y{i+1}",f"z{i+1}"]
    header+=['label']
    csv_writer.writerow(header)
    
# getting path of each image and joining the path to folder path 
    for img_name in os.listdir(image_folder):
        total+=1
        img_path=os.path.join(image_folder,img_name)
    
        image=cv2.imread(img_path)
        if image is None:
            print(f"Cant read the image {img_path}")
            continue
    
        img_rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
        result=hands.process(img_rgb)
        
        # after processing the image we are extracting and writing landmarks into csv
    
        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                row=[]
                for lm in hand_landmarks.landmark:
                    row+=[lm.x,lm.y,lm.z]
                row.append(img_name[0])
                csv_writer.writerow(row)
        else:
            not_detected+=1
            print(f"No hands detected {img_name}")

hands.close()
print(f"landmarks saved to {output_csv}")
print(total,not_detected)
                
                