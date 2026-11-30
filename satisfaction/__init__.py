"""
Restaurant customer-satisfaction analytics.

Reads restaurant / CCTV video, finds every face, recognises who is who (so one
customer keeps one ID for the whole recording), reads facial expressions, and
writes an annotated video plus CSV reports.

Run it with:  python -m satisfaction --sources my_video.mp4
"""

__version__ = "1.0.0"
