# Federal-funds-rate-explorer
# The program analyzes historical effective federal funds rates and market volume and allows users to select months, view statistics and graphs.
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import pandas as pd

def load_data(file):
# Load and cleans and organizes the federal funds rate data.
# params: file, the name of the CSV file
# returns:a DataFrame containing  cleaned data
# side effects:Reads a CSV file
    data= pd.read_csv(file) #read file
    data= data.drop_duplicates() #remove duplicates
    data= data[data['Rate Type'] == "EFFR"]
    #select the chosen columns below
    columns = ['Effective Date', 'Rate (%)', '1st Percentile (%)', '25th Percentile (%)', '75th Percentile (%)', '99th Percentile (%)', 'Volume ($Billions)', 'Target Rate From (%)', 'Target Rate To (%)']
    data = data[columns].dropna()
    data.columns = ['Date', 'Rate', 'P1', 'P25', 'P75', 'P99', 'Volume', 'Lower', 'Upper']   #Rename the columns
    #Remove invalid volumes, target ranges and percentiles
    data= data[data["Volume"]> 0]
    data = data[data['Lower'] <= data['Upper']]
    data= data[data['P1']<= data['P25']]
    data= data[data['P25'] <= data['P75']]
    data= data[data['P75'] <= data['P99']]
    #Convert dates and create month and day column
    data['Date']= pd.to_datetime(data['Date'], format='%m/%d/%Y')
    data= data.sort_values(by='Date')
    data['Month']= data['Date'].dt.strftime('%Y-%m')
    data['Day']= data['Date'].dt.strftime('%Y-%m-%d')
    return data

def ask_choice(prompt, choice):
    # Request user input until a valid option given
    # params: the prompt, the message displayed to the user
    # choice: list of valid option
    # returns: user's selection
    # side effects: messages priting and receives user input
    answer= input(prompt).strip()
    while answer not in choice:
        print("Please select one of the listed options.")
        answer= input(prompt).strip()
    return answer

def select_months(data): 
    # Allow user to select all months or a range of months.
    # params: the data or a DataFrame containing the federal funds rate data
    # returns: dataFrame containing selected months
    # side effects: prints months/receives input as well
    months = list(data['Month'].unique())
    print("Available months:", months)
    start = ask_choice('Start month (YYYY-MM) or all: ', months + ['all'])
    if start == 'all':
        return data
    possibility =[month for month in months if month >= start]  #only allow end months which are equal to or later than the start month
    print("Possible end months:", possibility)
    end= ask_choice("End month (YYYY-MM): ", possibility)
    selected= data[data['Month'] >= start]
    return selected[selected['Month']<= end]

def date_range(data):
    # Finds first and last dates of data
    # params: the DataFrame containing the data we select
    # returns: string containing the first and last dates
    # side effects: N/A
    return data["Day"].iloc[0] + " to " + data['Day'].iloc[-1]

def show_statistics(data):
    # Calculates and displays interest rate and market volume stats.
    # params: The DataFrame with our data
    # returns: N/A
    # side effects: prints statistics and monthly averages
    print("\nSelected dates:", date_range(data))
    print("Reported days:", len(data))
    print("Mean EFFR(%):", data['Rate'].mean())
    print("Median EFFR(%):", data['Rate'].median())
    print("Mean daily volume($ billions):", data['Volume'].mean()) #Calculating monthly averages
    print("\nMonthly averages for the available days:")
    summary= data[['Month', 'Rate', 'Volume']]
    grouped= summary.groupby('Month') #grouping by month
    print(grouped.mean())

def plot_rates(data):
    # Creates graphs of historical interest rates, also average daily volume
    # params: DataFrame with data
    # returns: N/A
    # side effects: Save png file and prints filename
    fig, ax= plt.subplots(2, 1, figsize=(11, 8))
    fig.suptitle("Federal funds market  |  " + date_range(data))
    #Below plots the effective federal funds rate and also the upper and lower targets
    ax[0].plot(data['Date'], data['Upper'], color='navy',
               linestyle='--', label='Upper target')
    ax[0].plot(data['Date'], data['Rate'], color='blue',
               marker=".", label='Effective rate')
    ax[0].plot(data['Date'], data['Lower'], color='steelblue',
               linestyle='--', label='Lower target')
    ax[0].set(title='Daily effective rate and target range',
              xlabel='Effective date', ylabel='Rate (%)')
    ax[0].tick_params(axis='x', rotation=25)
    ax[0].legend()
    ax[0].grid(True)
    monthly_data= data[['Month', 'Volume']]
    grouped= monthly_data.groupby('Month')
    averages= grouped.mean() 
    monthly= averages['Volume'] #Calculate the average daily volume

    #bar graph created showing the average daily volume by the month
    positions= np.arange(len(monthly))
    ax[1].bar(positions, monthly.values, color='royalblue', width=0.65)
    ax[1].xaxis.set_ticks(positions)
    ax[1].xaxis.set_ticklabels(monthly.index)
    ax[1].tick_params(axis='x', rotation=30)
    ax[1].set(title='Average daily volume by month (available days only)',
              xlabel='Month', ylabel='Volume ($ billions)')
    fig.tight_layout() #ensure layout readability
    name= "rates_" + data['Month'].iloc[0] + '_' + data['Month'].iloc[-1] + '.png'
    fig.savefig(name) #save the figure
    print('Saved', name)

def classify_rates(data):
    # KNN used to classify historical federal funds rates
    # params: the DataFrame with federal funds rate data
    # returns: N/A
    # side effects: Prints prediction results while saves a confusion matrix in png
    features= pd.DataFrame({'Volume': data['Volume']})
    features['Middle spread']= data['P75'] - data['P25']
    features['Outer spread']= data['P99'] - data['P1']

    #Below convert interest rates into strings for classification label
    labels= []
    for rate in data['Rate']:
        labels.append(str(rate))
    X= features
    y= pd.Series(labels, index=data.index)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)  #split into 75% training data and 25% testing
    scaler = StandardScaler()
    scaler.fit(X_train)
    X_train = pd.DataFrame(scaler.transform(X_train), columns=X_train.columns, index=X_train.index)
    X_test = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)
    model_knn= KNeighborsClassifier(n_neighbors=1) #train KNN model and predict the interest rates for the test data
    model_knn.fit(X_train, y_train)
    y_predict= model_knn.predict(X_test)
    print('Training days:', len(X_train))
    print('Test days:', len(X_test))
    print('Historical classification accuracy:', model_knn.score(X_test, y_test))
    conf_matrix= confusion_matrix(y_test, y_predict)  # Create confusion matrix to compare actual slash preedicted rates
    print('Rate labels (%):', model_knn.classes_)
    print(conf_matrix)
    displ= ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=model_knn.classes_)
    fig, ax = plt.subplots(1, 1, figsize=(8, 6)) #plottings
    displ.plot(ax=ax)
    ax.set(title='Historical EFFR classification(number of days)', xlabel='Predicted rate (%)', ylabel='Actual rate (%)')
    fig.tight_layout()
    fig.savefig('predictions.png')
    print('Saved predictions.png')

def main():
    # Displays the menu, running all the above and analysis selected by the user
    # params: N/A
    # returns: N/A
    # side effects: reads CSV file, recieve user input, and prints results and saves graphs
    print("Federal Funds Rate Explorer")
    print("This program explores historical Effective Federal Funds Rates also known as EFFR.")
    print("It represents the interest rate at which banks and other eligible institutions")
    print("that borrow federal funds overnight.")
    print("The data is provided by the Federal Reserve Bank of New York.")
    print("Hopefully, this information can help traders understand current trends and its potential impact")
    print("on the stock market.")
    print("Happy hunting.")
    print()
    data= load_data('FFR 16-26.csv')
    if len(data)== 0 or len(data['Date'].unique())!=len(data):
        print('Check the file for missing or repeated dates.')
        return
    print('Available dates:', date_range(data))
    print('KNN uses a random test sample from all available months.')
    choice= ''
    while choice!='4':  #display menu until the user wants to exit
        print('\n1. Explore rates and volume by month')
        print('2. Classify historical rates on a 25% test sample')
        print('3. Run both analyses')
        print('4. Exit')
        choice= ask_choice('Choose an option: ', ['1', '2', '3', '4'])
        if choice == '1' or choice == '3':
            selected= select_months(data)
            show_statistics(selected)
            plot_rates(selected) #run KNN classification with all available months
        if choice == '2' or choice== '3':
            classify_rates(data)
if __name__ == '__main__':
    main()
