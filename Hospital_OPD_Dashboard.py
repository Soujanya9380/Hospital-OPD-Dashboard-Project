import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("darkgrid")

#Data creation
np.random.seed(42)
n = 12000

data = pd.DataFrame({
    "Patient_ID": np.arange(1, n + 1),
    "Visit_Date": np.random.choice(
        pd.date_range("2024-01-01", "2024-06-30"), n
    ),
    "Department": np.random.choice(
        ["General Medicine", "Orthopedics", "Pediatrics", "Cardiology", "ENT"], n
    ),
    "Doctor_ID": np.random.choice(
        ["D1", "D2", "D3", "D4", "D5", "D6", "D7"], n
    ),
    "Arrival_Time_Min": np.random.randint(480, 960, n),
    "Waiting_Time_Min": np.random.randint(5, 120, n),
    "Consultation_Time_Min": np.random.randint(5, 30, n),
    "Age": np.random.randint(1, 85, n),
    "Gender": np.random.choice(["Male", "Female"], n)
})
data["Consultation_Start_Min"] = data["Arrival_Time_Min"] + data["Waiting_Time_Min"]
data["Consultation_End_Min"] = data["Consultation_Start_Min"] + data["Consultation_Time_Min"]

data["Visit_Date"] = pd.to_datetime(data["Visit_Date"])
data["Arrival_Hour"] = data["Arrival_Time_Min"] // 60
data["Visit_Day"] = data["Visit_Date"].dt.day_name()


#Cleaning
data = data[data["Waiting_Time_Min"] <= 180]


#Categorical
day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
data["Visit_Day"] = pd.Categorical(data["Visit_Day"], categories=day_order, ordered=True)


# Aggregations
patients_per_hour = data.groupby("Arrival_Hour")["Patient_ID"].count()
dept_wait = data.groupby("Department")["Waiting_Time_Min"].mean().sort_values()
doctor_load = data.groupby("Doctor_ID")["Patient_ID"].count()
day_trend = data.groupby("Visit_Day")["Patient_ID"].count()
hourly_wait = data.groupby("Arrival_Hour")["Waiting_Time_Min"].mean()


# KPI
total_patients = data["Patient_ID"].nunique()
avg_wait = data["Waiting_Time_Min"].mean()
peak_hour = patients_per_hour.idxmax()
crowded_dept = dept_wait.idxmax()



# Dashboard
plt.figure(figsize=(22, 13))
plt.suptitle(
    "Hospital OPD Patient Flow & Waiting Time Dashboard",
    fontsize=15, fontweight="bold"
)

# Patients per Hour
plt.subplot(2, 4, 1)
patients_per_hour.plot(kind="bar")
plt.axvline(x=patients_per_hour.index.get_loc(peak_hour), linestyle="--")
plt.title("Patients Arrival per Hour")
plt.xlabel("Hour")
plt.ylabel("Patients")

# Avg Waiting by Department
plt.subplot(2, 4, 2)
sns.barplot(x=dept_wait.values, y=dept_wait.index)
plt.title("Avg Waiting Time by Department")
plt.xlabel("Minutes")
plt.ylabel("")

# Waiting Time Distribution
plt.subplot(2, 4, 3)
sns.histplot(data["Waiting_Time_Min"], bins=20, kde=True)
plt.axvline(avg_wait, linestyle="--")
plt.title("Waiting Time Distribution")
plt.xlabel("Minutes")
plt.ylabel("Count")

# Doctor Workload
plt.subplot(2, 4, 4)
sns.barplot(x=doctor_load.index, y=doctor_load.values)
plt.axhline(doctor_load.mean(), linestyle="--")
plt.title("Doctor Workload")
plt.xlabel("Doctor")
plt.ylabel("Patients")

# Patient Flow by Day
plt.subplot(2, 4, 5)
sns.barplot(x=day_trend.index, y=day_trend.values)
plt.title("Patient Flow by Day")
plt.xlabel("Day")
plt.ylabel("Patients")
plt.xticks(rotation=30)

# Avg Waiting vs Hour
plt.subplot(2, 4, 6)
sns.lineplot(x=hourly_wait.index, y=hourly_wait.values, marker="o")
plt.title("Avg Waiting Time by Hour")
plt.xlabel("Hour")
plt.ylabel("Minutes")

# KPI Cards
plt.subplot(2, 3, 6)
plt.axis("off")
plt.title("Key KPIs", pad=1, fontsize=15)
plt.text(0.05, 0.80, f"Total Patients: {total_patients}", fontsize=14)
plt.text(0.05, 0.65, f"Average Waiting Time: {avg_wait:.2f} min", fontsize=14)
plt.text(0.05, 0.50, f"Peak Hour: {peak_hour}:00", fontsize=14)
plt.text(0.05, 0.35, f"Most Crowded Dept: {crowded_dept}", fontsize=14)

plt.subplots_adjust(
    left=0.05,
    right=0.98,
    top=0.88,
    bottom=0.07,
    wspace=0.35,
    hspace=0.45
)

plt.show()