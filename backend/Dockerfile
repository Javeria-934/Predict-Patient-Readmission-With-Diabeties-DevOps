# PHP API
FROM php:8.4-apache

# Port 8080 lets Apache run without root rights.
RUN sed -i 's/Listen 80$/Listen 8080/' /etc/apache2/ports.conf \
    && printf 'ServerTokens Prod\nServerSignature Off\nServerName localhost\n' >> /etc/apache2/apache2.conf
COPY docker/site.conf /etc/apache2/sites-available/000-default.conf

COPY src/ /app/src/
COPY public/ /app/public/

USER www-data
EXPOSE 8080
