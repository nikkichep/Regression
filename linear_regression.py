def closed_form(X, Y, lambda_factor):
        """
            Computes the closed form solution of linear regression with L2 regularization.

                Args:
                        X - (n, d + 1) NumPy array (n datapoints each with d features plus the bias feature in the first column)
                                Y - (n, ) NumPy array containing the labels (a number from 0-9) for each data point
                                        lambda_factor - the regularization constant (scalar)

                                            Returns:
                                                    theta - (d + 1, ) NumPy array containing the weights of linear regression.
                                                        """
                                                            # Compute the closed-form solution: θ = (XᵀX + λI)⁻¹ XᵀY
                                                                # Step 1: Compute XᵀX
                                                                    XT_X = np.dot(X.T, X)
                                                                        
                                                                            # Step 2: Add regularization term λI (same size as XT_X)
                                                                                lambda_I = lambda_factor * np.identity(X.shape[1])
                                                                                    
                                                                                        # Step 3: Invert (XᵀX + λI)
                                                                                            XT_X_inv = np.linalg.inv(XT_X + lambda_I)
                                                                                                
                                                                                                    # Step 4: Compute XᵀY
                                                                                                        XT_Y = np.dot(X.T, Y)
                                                                                                            
                                                                                                                # Step 5: Multiply to get θ
                                                                                                                    theta = np.dot(XT_X_inv, XT_Y)
                                                                                                                        
                                                                                                                            return theta