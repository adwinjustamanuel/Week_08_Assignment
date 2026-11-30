# Relational map and joins

## Entity relationships

```text
warehouses (warehouse_id) -----< orders (warehouse_id)
customers (customer_id) -------< orders (customer_id) -----< order_items (order_id) >----- products (sku)
                                    |
                                    +----- deliveries (order_id) [0/1, exactly one row in this dataset]
                                    +----- support_tickets (order_id) [0-many]
                                    +----- customer_feedback (order_id) [0/1]
customers (customer_id) -------< app_sessions (customer_id) [many; duplicate ingestion rows exist]
customers (customer_id) -------< service_outreach (customer_id) [0-many]
```

## Grain of each source

| Table | One row represents | Key |
|---|---|---|
| customers | A registered customer | `customer_id` |
| warehouses | A fulfilment warehouse | `warehouse_id` |
| products | A catalog SKU | `sku` |
| orders | An order attempt | `order_id` |
| order_items | An order line | `order_item_id` |
| deliveries | The delivery lifecycle for an order | `order_id` |
| app_sessions | One logged app/web session | `session_id` (deduplicate) |
| support_tickets | One customer-service case | `ticket_id` |
| customer_feedback | One submitted rating | `feedback_id` |
| service_outreach | An attempted proactive contact | `outreach_id` |

