# Multi-stage build for the RTI backend control plane.
# The base image is pinned to the validated MSRV (rustc major.minor). Update this
# tag whenever the project's minimum supported Rust version changes.
FROM rust:1.97-slim AS builder
RUN apt-get update && apt-get install -y pkg-config libssl-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY backend/Cargo.toml backend/Cargo.lock ./backend/
COPY backend/src ./backend/src
COPY backend/tests ./backend/tests
WORKDIR /src/backend
RUN cargo build --release

FROM debian:trixie-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=builder /src/backend/target/release/rti-backend /usr/local/bin/rti-backend
EXPOSE 8080
USER 10001
CMD ["rti-backend"]

