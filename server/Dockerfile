FROM node:22-alpine AS builder
WORKDIR /app

COPY packages/protocol/package.json ./packages/protocol/
COPY packages/protocol/tsconfig.json ./packages/protocol/
COPY packages/protocol/src ./packages/protocol/src
RUN cd /app/packages/protocol && npm install && npm run build && npm prune --omit=dev

COPY packages/core/package.json ./packages/core/
COPY packages/core/tsconfig.json ./packages/core/
COPY packages/core/src ./packages/core/src
RUN cd /app/packages/core && npm install && npm run build && npm prune --omit=dev

COPY server/package.json ./server/
COPY server/tsconfig.json ./server/
COPY server/src ./server/src
RUN cd /app/server && npm install && npm run build && npm prune --omit=dev

FROM node:22-alpine
RUN apk add --no-cache ffmpeg curl

WORKDIR /app/server
COPY --from=builder /app/packages/protocol/package.json /app/packages/protocol/package.json
COPY --from=builder /app/packages/protocol/dist /app/packages/protocol/dist
COPY --from=builder /app/packages/core/package.json /app/packages/core/package.json
COPY --from=builder /app/packages/core/dist /app/packages/core/dist
COPY --from=builder /app/packages/core/node_modules /app/packages/core/node_modules
COPY --from=builder /app/server/package.json ./package.json
COPY --from=builder /app/server/node_modules ./node_modules
COPY --from=builder /app/server/dist ./dist
COPY server/static ./static

RUN mkdir -p /data /data/enclave /data/stitched

ENV NODE_ENV=production
ENV PORT=8080
ENV RTI_SQLITE_PATH=/data/rti.sqlite
ENV RTI_STATIC_ASSETS_DIR=/app/server/static/assets
ENV RTI_ENCLAVE_DIR=/data/enclave
ENV RTI_STITCHED_DIR=/data/stitched

EXPOSE 8080

CMD ["node", "--no-warnings", "dist/index.js"]
