FROM node:22-alpine AS builder
WORKDIR /app

COPY package.json ./
RUN npm install

COPY tsconfig.json ./
COPY src ./src
RUN npm run build && npm prune --omit=dev

FROM node:22-alpine
RUN apk add --no-cache ffmpeg curl

WORKDIR /app
COPY --from=builder /app/package.json ./
COPY --from=builder /app/node_modules ./node_modules
COPY --from=builder /app/dist ./dist
COPY static ./static

RUN mkdir -p /data /data/enclave /data/stitched

ENV NODE_ENV=production
ENV PORT=8080
ENV RTI_SQLITE_PATH=/data/rti.sqlite
ENV RTI_STATIC_ASSETS_DIR=/app/static/assets
ENV RTI_ENCLAVE_DIR=/data/enclave
ENV RTI_STITCHED_DIR=/data/stitched

EXPOSE 8080

CMD ["node", "--no-warnings", "dist/index.js"]
