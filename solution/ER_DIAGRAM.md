```mermaid
erDiagram
 CUSTOMERS ||--o{ ORDERS : places
 CUSTOMERS ||--o{ APP_SESSIONS : generates
 CUSTOMERS ||--o{ SUPPORT_TICKETS : opens
 CUSTOMERS ||--o{ SERVICE_OUTREACH : receives
 CUSTOMERS ||--o{ CUSTOMER_FEEDBACK : submits
 WAREHOUSES ||--o{ ORDERS : fulfils
 ORDERS ||--|{ ORDER_ITEMS : contains
 PRODUCTS ||--o{ ORDER_ITEMS : referenced_by
 ORDERS ||--o| DELIVERIES : has
 ORDERS ||--o{ SUPPORT_TICKETS : relates_to
 ORDERS ||--o| CUSTOMER_FEEDBACK : receives
```