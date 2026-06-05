"""
Module C - Correlation System for ISESS.
Handles seat zone mapping and event correlation between camera coordinates and student identities.
"""
from .seat_mapper import SeatMapper
from .event_correlator import EventCorrelator

__all__ = [
    "SeatMapper",
    "EventCorrelator",
]