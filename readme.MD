# 🎬 Sentiment Analysis System

This project analyzes **movie reviews** to classify whether they are **positive** or **negative** using Natural Language Processing (NLP) and Machine Learning.

---

## 🚀 Features

- Cleans and preprocesses text using **NLTK**
- Converts text into numerical features using **TF-IDF**
- Trains a **Support Vector Machine (SVM)** model
- Lets you test custom movie reviews via terminal input

---

## 🧠 Technologies Used

- Python
- NLTK
- scikit-learn
- pandas

---

## 🗂️ Project Structure

CantiLever_Project_1/
│
├── sentiment_analysis.py # main code
├── dataset.csv # dataset file
├── requirements.txt # dependencies
├── .gitignore # ignored files
└── README.md # project info

yaml
Copy code

---

## ⚙️ Setup Instructions

1. **Clone the repository**
   ```bash
   git clone https://github.com/Rudra3-spec/CantiLever_Project_1.git
   cd CantiLever_Project_1
   Create and activate virtual environment
   ```

bash
Copy code
python -m venv venv
venv\Scripts\activate # on Windows

# or

source venv/bin/activate # on macOS/Linux
Install dependencies

bash
Copy code
pip install -r requirements.txt
Run the program

bash
Copy code
python sentiment_analysis.py
🧪 Example Input
java
Copy code
Enter a movie review (or 'exit'):

> this movie was absolutely amazing!
> Predicted Sentiment: positive
> 🏁 Output
> Displays model accuracy and classification report

Predicts sentiment of new user-entered reviews

👨‍💻 Author
Rudraksh
Engineering Student | AI & Software Developer
