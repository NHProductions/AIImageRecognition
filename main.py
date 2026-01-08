import tkinter as tk
from tkinter import *
from tkinter import colorchooser 
import colorsys as cs
import id as id
import numpy as np
import cv2
import matplotlib as mpl
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from math import *
currentColor = [0, 0, 0]
GridX = 11
GridY = 11
cell_size = 50

def pick_color():
    color_code = colorchooser.askcolor(title="Choose Color")
    if color_code[0] is not None:  # user didn't cancel
        # RGB from color chooser (0-255)
        r, g, b = color_code[0]

        # Convert to a 1x1 BGR image for OpenCV
        bgr_pixel = np.uint8([[[b, g, r]]])  # OpenCV uses BGR
        hsv_pixel = cv2.cvtColor(bgr_pixel, cv2.COLOR_BGR2HSV)
        h, s, v = hsv_pixel[0,0]  # extract HSV values
        currentColor[0] = h;
        currentColor[1] = s;
        currentColor[2] = v;
        print(f"OpenCV HSV: H={h}, S={s}, V={v}")
        colorLabel.config(text=f"Color: {color_code[1]}")
        colorPick.config(bg=color_code[1])
def changePieValues(x, labels):
    values = [0]
    newlabels = ["Other"]
    colors = ["black"]
    for i in range(len(x)):
            if (x[i] > 1):
                  values.append(x[i])
                  newlabels.append(labels[i].capitalize() + f" ({x[i]:.2f}%)")
                  colors.append(labels[i])
            else:
                  values[0] += x[i]
    newlabels[0] = f"Others ({values[0]:.2f}%)"
    return [values, newlabels, colors]
fig = Figure()
ax = fig.add_subplot(111);
ax.clear()
def getPrediction():
    t = id.identifyColor(currentColor)
    print(t[0], t[1])
    pievars = id.confidenceScoresToPie(t[0])
    changedPieVals = changePieValues(pievars[0], pievars[1])
    ax.clear()
    ax.pie(changedPieVals[0], labels=changedPieVals[1], colors=changedPieVals[2])
    ax.set_title("Color confidence")
    pieChart.draw()
root = Tk(screenName="Glados")
root.title("Glados")
root.geometry("500x500")
root.grid()
for i in range(0,10):
            root.grid_rowconfigure(i, minsize=cell_size)
            root.grid_columnconfigure(i, minsize=cell_size)
colorPick = Button(root, text="Pick Color", command=pick_color)
colorPick.grid(sticky="nsew", column=1, columnspan=9, row=0, rowspan=1)

colorLabel = Label(root, text="Color: ")
colorLabel.grid(sticky="nsew", column=0, columnspan=1, row=0, rowspan=1)

predictButton = Button(root, text="Identify Color", command=getPrediction)
predictButton.grid(sticky="nsew", column=0, columnspan=10, row=1, rowspan=1)

predictOutput = Label(root, text="")
predictOutput.grid(sticky="nsew", column=0,columnspan=10,row=2,rowspan=1)

pieChartFrame = Frame(root)
pieChartFrame.grid(column=0, columnspan=2, row=3, rowspan=2, sticky="nsew")

pieChart = FigureCanvasTkAgg(fig, pieChartFrame)
pieChart.get_tk_widget().pack(fill=BOTH, expand=True)

root.mainloop();