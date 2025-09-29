
import face_recognition
import cv2
import numpy as np
from time import sleep
import os
import sys
import datetime
import pandas as pd
import smtplib
from email.message import EmailMessage
import imghdr

email_add = 'dhanapriya988@gmail.com'
email_pass = "said uvzg xujf gflc"
msg = EmailMessage()
msg['Subject'] = "unahtorized"
msg['From'] = "dhanapriya988@gmail.com"
msg['To'] = "hemalathavengai2002@gmail.com"
msg.set_content("authorized")

def email():
    with open('capture.jpg','rb')as f:
        file_data = f.read()
        file_type = imghdr.what(f.name)
        file_name = f.name
    msg.add_attachment(file_data, maintype = 'image', subtype = file_type, filename = file_name) 
    with smtplib.SMTP_SSL('smtp.gmail.com',465)as smtp:
        smtp.login(email_add,email_pass)
        smtp.send_message(msg)
# This is needed since the notebook is stored in the object_detection folder.
sys.path.append("..")


video_capture = cv2.VideoCapture(0)
print("Library Imported Succesfull")
import random
randomNumber = random.randint(1000, 9999)
z=randomNumber
print("Data Train_1")
NATHI_image = face_recognition.load_image_file("kavya.jpeg")
NATHI_face_encoding = face_recognition.face_encodings(NATHI_image)[0]
##print("Data Train_2")
### Load a second sample picture and learn how to recognize it.
##SACHITA_image = face_recognition.load_image_file("b.jpeg")
##SACHITA_face_encoding = face_recognition.face_encodings(SACHITA_image)[0]
##print("Data Train_3")
##SHERIN_image = face_recognition.load_image_file("c.jpeg")
##SHERIN_face_encoding = face_recognition.face_encodings(SHERIN_image)[0]
##print("Data Train_4")
##LAKSHMI_PRIYA_image = face_recognition.load_image_file("LAKSHMI PRIYA.jpg")
##LAKSHMI_PRIYA_face_encoding = face_recognition.face_encodings(LAKSHMI_PRIYA_image)[0]



print("Data Train Completed")
# Create arrays of known face encodings and their names
known_face_encodings = [
  NATHI_face_encoding
##  SACHITA_face_encoding,
##  SHERIN_face_encoding
]
known_face_names = [
  "kavya",
##  "b",
##  "c",
   
 ]
# Initialize some variables
face_locations = []
face_encodings = []
face_names = []
process_this_frame  = True
a1=0
count = 1
a2=0
while True:
##    serial_func()

    # Grab a single frame of video
    ret, frame = video_capture.read(0)
    # Resize frame of video to 1/4 size for faster face recognition processing
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    # Convert the image from BGR color (which OpenCV uses) to RGB color (which face_recognition uses)
    rgb_small_frame = small_frame[:, :, ::-1]
    # Only process every other frame of video to save time
    if process_this_frame:
        # Find all the faces and face encodings in the current frame of video
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
        face_names = []
        for face_encoding in face_encodings:
            # See if the face is a match for the known face(s)
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
            name = "Unknown"
            
            # Or instead, use the known face with the smallest distance to the new face
            face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                name = known_face_names[best_match_index]

            face_names.append(name)

    process_this_frame = not process_this_frame


    # Display the results
    for (top, right, bottom, left), name in zip(face_locations, face_names):
        # Scale back up face locations since the frame we detected in was scaled to 1/4 size
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        # Draw a box around the face
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)

        # Draw a label with a name below the face
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 0, 255), cv2.FILLED)
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(frame, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)
        #cv2.imwrite('%s/%s.png' % (path,count),frame) 
        count += 1
        cv2.imshow('Video', frame)

        cv2.imwrite("capture.jpg",frame)

        if(name=="kavya"):
            print("kavya")
           
##
##        if(name=="b"):
##            print("b")

##        if(name=="c"):
##            print("c")
          
        if((name=="Unknown") and (a1==1)):
            print("a")
            cv2.imshow('capture.jpg',cv2.resize(frame,(512,512)))
            sleep(2)
            email()
            print("mail send")
    cv2.imshow('frame',cv2.resize(frame,(800,600)))
    # Hit 'q' on the keyboard to quit!
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release handle to the webcam
video_capture.release()
cv2.destroyAllWindows()

