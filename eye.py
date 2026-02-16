import cv2
import numpy as np

img=cv2.imread("C:\\Users\\berza\\OneDrive\\Documenten\\cv\\circlr detection\\eye.jpg",cv2.IMREAD_COLOR)
grey=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

#noisereduction
grey_blur=cv2.blur(grey,(9,9),2)
#hough circle detects circlular image
detected_circle=cv2.HoughCircles(
    grey_blur,                    #input image(grey_scale)
    cv2.HOUGH_GRADIENT,           #detection method
    1,                            #dp inverse ratio of resolutain
    20,                           #minimin distance between cicle centers
    param1=50,                    #upper thresh hold
    param2=50,                    
    minRadius=30,                  #minimum circle radius
    maxRadius=80,                 #maximum circle radius
)
if detected_circle is not None:
    detected_circle=np.uint16(np.around(detected_circle))  #rounds circle value
    for i in detected_circle[0, :]:
        a,b,r=i[0],i[1],i[2]
        cv2.circle(img,(a,b),r,(0,255,0),2)
        cv2.circle(img,(a,b),1,(255,0,0),3)
        cv2.imshow("detected circle",img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()