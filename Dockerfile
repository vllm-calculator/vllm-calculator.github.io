FROM nginx:1.27-alpine

COPY index.html /usr/share/nginx/html/index.html
COPY js /usr/share/nginx/html/js

EXPOSE 80

HEALTHCHECK --interval=30s --timeout=3s \
  CMD wget -q --spider http://localhost/ || exit 1
