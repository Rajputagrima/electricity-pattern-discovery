from sqlalchemy import create_engine, Column, String, Float, Integer, DateTime, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATABASE_URL = f"sqlite:///{os.path.join(BASE_DIR, 'electricity.db')}"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class ConsumptionRecord(Base):
    __tablename__ = "consumption"
    id = Column(Integer, primary_key=True, index=True)
    household = Column(String)
    timestamp = Column(DateTime)
    consumption_kw = Column(Float)
    is_anomaly_truth = Column(Boolean, default=False)

class Alert(Base):
    __tablename__ = "alerts"
    id = Column(Integer, primary_key=True, index=True)
    household = Column(String)
    anomaly_score = Column(Float)
    motif_explanation = Column(String)
    timestamp = Column(DateTime)

Base.metadata.create_all(bind=engine)