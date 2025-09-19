from tkinter import *
import tkinter
from tkinter import filedialog
import numpy as np
from tkinter.filedialog import askopenfilename
import pandas as pd
from tkinter import simpledialog
from sklearn.model_selection import train_test_split
from sklearn import linear_model
import matplotlib.pyplot as plt
from sklearn.svm import SVR

main = tkinter.Tk()
main.title("Top-N Popular Videos")  # designing main screen
main.geometry("1300x1200")

global filename
global X
global X_train, X_test, Y_train, Y_test
popular_video = []
nonpopular_video = []
label = []
video = []


def getVideo(test):
    name = ''
    for i in range(len(X)):
        if X[i].all() == test.all():
            name = video[i]
            break
    return name


def create_ratio(df, col1, col2):
    df[col1] = df[col1].astype(float)
    df[col2] = df[col2].astype(float)
    top = df[col1]
    bottom = df[col2]
    return top / bottom


def upload():  # function to upload tweeter profile
    global filename
    filename = filedialog.askopenfilename(initialdir="dataset")
    text.delete('1.0', END)
    text.insert(END, filename + " loaded\n");


def earlyBehave():
    text.delete('1.0', END)
    global X
    global label
    global video
    label.clear()
    video.clear()
    train = pd.read_csv(filename)
    train['dislikes_behaviour'] = create_ratio(train, 'dislikes', 'views')
    train['likes_behaviour'] = create_ratio(train, 'likes', 'views')
    train['comments_behaviour'] = create_ratio(train, 'comment_count', 'views')

    for i in range(len(train)):
        dislike = train._get_value(i, 'dislikes_behaviour')
        like = train._get_value(i, 'likes_behaviour')
        comment = train._get_value(i, 'comments_behaviour')
        if like > dislike and like > comment:
            label.append(1)
        else:
            label.append(0)
    label = np.asarray(label)

    train.drop('trending_date', axis=1, inplace=True)
    train.drop('channel_title', axis=1, inplace=True)
    train.drop('title', axis=1, inplace=True)
    train.drop('category_id', axis=1, inplace=True)
    train.drop('publish_time', axis=1, inplace=True)
    train.drop('tags', axis=1, inplace=True)
    train.drop('views', axis=1, inplace=True)
    train.drop('likes', axis=1, inplace=True)
    train.drop('dislikes', axis=1, inplace=True)
    train.drop('comment_count', axis=1, inplace=True)
    train.drop('thumbnail_link', axis=1, inplace=True)
    train.drop('comments_disabled', axis=1, inplace=True)
    train.drop('ratings_disabled', axis=1, inplace=True)
    train.drop('video_error_or_removed', axis=1, inplace=True)
    train.drop('description', axis=1, inplace=True)

    X = train.values[:, 1:4]
    video = train.values[:, 0]

    text.insert(END, 'Total videos found in dataset is : ' + str(len(X)) + "\n")


def generateModel():
    global X_train, X_test, Y_train, Y_test
    X_train, X_test, Y_train, Y_test = train_test_split(X, label, test_size=0.2, random_state=0)

    text.insert(END, 'Total videos found in dataset is : ' + str(len(X)) + "\n")
    text.insert(END, 'Total videos used to train MLR Algorithm ; ' + str(len(X_train)) + "\n")
    text.insert(END, 'Total videos used to test MLR Algorithm ; ' + str(len(X_test)) + "\n")


def MLR():
    global X_train, X_test, Y_train, Y_test
    text.delete('1.0', END)
    popular_video.clear()
    nonpopular_video.clear()
    model = SVR()
    model.fit(X_train, Y_train)
    y_pred = model.predict(X_test)
    print(y_pred)
    print(len(y_pred))
    for i in range(len(y_pred)):
        if y_pred[i] < 0.50:
            videoname = getVideo(X_test[i])
            nonpopular_video.append(y_pred[i])
            text.insert(END, str(videoname) + ' is a NON-POPULAR video\n')
        if y_pred[i] > 0.70 and len(popular_video) <= 30:
            videoname = getVideo(X_test[i])
            popular_video.append(y_pred[i])
            text.insert(END, str(videoname) + ' is a POPULAR video\n')


def graph():
    plt.figure(figsize=(10, 6))
    plt.grid(True)
    plt.xlabel('Videos')
    plt.ylabel('Counts/Non-Popularity Ratio')
    plt.plot(popular_video, 'ro-', color='indigo')
    plt.plot(nonpopular_video, 'ro-', color='red')
    # plt.xticks(X_test.index)
    plt.title('Attitude Behaviour on Videos Graph')
    plt.show()


def exit():
    global main
    main.destroy()


font = ('times', 16, 'bold')
title = Label(main, text='Predicting the Top-N Popular Videos via a Cross-Domain Hybrid Model', justify=LEFT)
title.config(bg='lavender blush', fg='DarkOrchid1')
title.config(font=font)
title.config(height=3, width=120)
title.place(x=100, y=5)
title.pack()

font1 = ('times', 12, 'bold')
uploadButton = Button(main, text="Upload Youtube Videos Dataset", command=upload)
uploadButton.place(x=10, y=100)
uploadButton.config(font=font1)

earlyButton = Button(main, text="Calculate Early View Behaviour & Apply MLP", command=earlyBehave)
earlyButton.place(x=400, y=100)
earlyButton.config(font=font1)

trainButton = Button(main, text="Generate Train Test Model", command=generateModel)
trainButton.place(x=10, y=150)
trainButton.config(font=font1)

mlrButton = Button(main, text="Run Multivariate Linear Regression", command=MLR)
mlrButton.place(x=400, y=150)
mlrButton.config(font=font1)

graphButton = Button(main, text="Behaviour Likes/Dislikes Video Graph", command=graph)
graphButton.place(x=10, y=200)
graphButton.config(font=font1)

exitButton = Button(main, text="Close Application", command=exit)
exitButton.place(x=400, y=200)
exitButton.config(font=font1)

text = Text(main, height=18, width=130)
scroll = Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=10, y=250)
text.config(font=font1)

main.config(bg='light coral')
main.mainloop()
