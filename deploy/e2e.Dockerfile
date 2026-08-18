FROM node:22-alpine
WORKDIR /app
COPY deploy/e2e.mjs /app/e2e.mjs
USER node
CMD ["node", "/app/e2e.mjs"]
