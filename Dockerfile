# syntax=docker/dockerfile:1
# Static binary on distroless: no shell, runs as nonroot.
FROM golang:1.26.11-alpine AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY apps ./apps
COPY packages ./packages
RUN CGO_ENABLED=0 go build -trimpath -ldflags='-s -w' -o /out/server ./apps/web/cmd/server

FROM gcr.io/distroless/static-debian13:nonroot
WORKDIR /srv
COPY --from=build /out/server /server
COPY README.md llms.txt ./
COPY docs ./docs
COPY skills ./skills
ENV APP_ENV=production PORT=3000 DOCS_ROOT=/srv
EXPOSE 3000
CMD ["/server", "serve"]
