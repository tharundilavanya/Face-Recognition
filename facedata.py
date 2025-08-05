import cv2
import numpy as np

cap = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_alt.xml")

skip = 0
face_data =[] #list storing each face data
dataset_path = "./face_dataset/" #faces i record is stored here

file_name = input("Enter the name of person: ")

while True:
    ret, frame = cap.read()
    
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) #converting rgb to grayscale
    
    if ret ==False:
        continue
    
    faces = face_cascade.detectMultiScale(gray_frame,1.3,5) #detecting faces in the frame (frame name, scaling factor, no of neighbors - k)
    if len(faces) == 0: #if no face                         #detectMultiScale outputs the x, y, w, h cordinates
        continue
    
    k=1
    
    faces = sorted(faces, key = lambda x: x[2]*x[3], reverse = True) #sorting faces by area of face in desc,  area= faces[2]*faces[3]; here faces is a array like x,y,w,h
    
    skip +=1
    
    for face in faces[:1]:
        (x, y, w, h) = face
        
        offset = 5
        face_offset = frame[y-offset:y+h+offset,x-offset:x+w+offset] 
        face_selection = cv2.resize(face_offset,(100,100))
        
        if skip % 10 == 0:
            face_data.append(face_selection)
            print(len(face_data))
    
        cv2.imshow(str(k),face_selection)
        k+=1
        
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2) #drawing green rectangle around face
    
    cv2.imshow("faces",frame)
    
    key_pressed = cv2.waitKey(1) & 0xFF
    if key_pressed==ord("q"):
        break
    
face_data = np.array(face_data) #convert to a numpy array
face_data = face_data.reshape((face_data.shape[0], -1))
print(face_data.shape)
    
np.save(dataset_path + file_name, face_data)
print("Dataset saved at : {}".format(dataset_path + file_name + '.npy'))
    
cap.release()
cv2.destroyAllWindows()