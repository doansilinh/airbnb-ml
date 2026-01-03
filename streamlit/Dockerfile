
FROM python:3.10-slim



COPY /requirements.txt /
# This runs pip install for all the packages listed in your requirements.txt file.
RUN pip install --no-cache-dir -r requirements.txt

RUN mkdir /app
WORKDIR /app