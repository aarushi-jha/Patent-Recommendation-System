import sqlite3
import random
import os

# Path to patents.db
DB_PATH = os.path.join("..", "data", "patents.db")  # adjust if running from scripts/

# Domains
DOMAINS = ["Artificial Intelligence", "Healthcare", "Blockchain", "Automotive", 
           "Agriculture", "Cybersecurity", "Telecommunications", "Energy", 
           "AR/VR", "FinTech", "Logistics"]

# Countries
COUNTRIES = ["US", "IN", "CN", "JP", "DE"]

# Expanded word lists for realistic titles
ADJECTIVES = ["Advanced", "Smart", "Autonomous", "Efficient", "Innovative", "Adaptive",
              "Scalable", "Modular", "Predictive", "Intelligent", "Robust", "Dynamic",
              "Flexible", "Portable", "High-Precision", "Next-Gen", "Distributed", "Cognitive",
              "Secure", "Optimized", "Fault-Tolerant", "Ultra-Low Power", "Self-Learning",
              "Reconfigurable", "Cloud-Based", "Hybrid", "Real-Time", "Multi-Agent", "Quantum",
              "Bio-Inspired"]

TECH_TERMS = ["Algorithm", "System", "Device", "Method", "Network", "Apparatus", "Framework",
              "Platform", "Architecture", "Protocol", "Model", "Interface", "Engine", "Controller",
              "Module", "Mechanism", "Solution", "Processor", "Instrument", "Software", "Hardware",
              "Application", "Subsystem", "Simulator", "Sensor Array", "Data Pipeline",
              "Neural Network", "Control Unit", "Virtual Machine", "Signal Processor"]

OBJECTS = ["Robot", "Sensor", "Machine", "Platform", "Interface", "Module", "Engine", "Controller",
           "Hub", "Terminal", "Processor", "Instrument", "Vehicle", "Drone", "Wearable", "Implant",
           "Biochip", "Reactor", "Antenna", "Actuator", "Monitor", "Controller", "Nanodevice",
           "Microgrid", "Gateway", "Station", "Module Cluster", "Autonomous Agent", "Smart Appliance",
           "IoT Device", "Bioreactor"]

# Connect to database
conn = sqlite3.connect(DB_PATH)
cur = conn.cursor()

# Ensure patents table exists
cur.execute("""
CREATE TABLE IF NOT EXISTS patents (
    patent_id TEXT PRIMARY KEY,
    title TEXT,
    domain TEXT,
    country TEXT
)
""")
conn.commit()

# Find current max patent_id
cur.execute("SELECT MAX(patent_id) FROM patents")
max_id_str = cur.fetchone()[0]

if max_id_str is None:
    max_id = 0
else:
    max_id = int(max_id_str[1:])  # Remove 'P' prefix

# Number of new patents to add
PATENTS_TO_ADD = 50

for i in range(1, PATENTS_TO_ADD + 1):
    new_id_num = max_id + i
    new_id = f"P{new_id_num:03d}"  # e.g., P051
    domain = random.choice(DOMAINS)  # strictly from your list
    country = random.choice(COUNTRIES)
    title = f"{random.choice(ADJECTIVES)} {random.choice(TECH_TERMS)} for {random.choice(OBJECTS)}"

    cur.execute(
        "INSERT INTO patents (patent_id, title, domain, country) VALUES (?, ?, ?, ?)",
        (new_id, title, domain, country)
    )

conn.commit()
conn.close()

print(f"✅ Added {PATENTS_TO_ADD} new realistic patents.")
